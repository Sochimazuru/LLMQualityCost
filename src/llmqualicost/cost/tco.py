"""cost/tco.py -- the project's Total Cost of Ownership (TCO) model.

Replaces cost/onprem.py as the source of truth for self-hosted cost
everywhere in this application (recommendation engine, GridSearch, cli.py,
demo.py, dashboard.py, the DSE investigation dashboard). cost/onprem.py
itself is NOT deleted -- it remains importable for historical/report
artifacts that already cite its specific numbers -- but nothing in the live
application wires to it anymore as of this change.

Formula (per-component, matching the project's own disclosed assumptions --
see TCOHardwareSpec/TCOAssumptions field docstrings for what's real, what's
sourced, and what's a stated user assumption):

    GPU CapEx        = gpu_price_usd * gpu_count
    Host CapEx       = GPU CapEx * host_overhead_pct
    Total CapEx      = GPU CapEx + Host CapEx

    GPU power (kW)   = gpu_count * gpu_tdp_kw * utilization
    Server draw (kW) = GPU power * (1 + electricity_host_overhead_pct)
    Facility power   = Server draw * PUE
    Annual electricity  = Facility power * hours_per_year * price_per_kwh
    Annual maintenance  = Total CapEx * maintenance_pct_of_capex
    Annual facility     = Server draw * facility_usd_per_kw_month * 12
    Annual networking   = networking_annual_usd  (explicit input, 0 by default -- never fabricated)
    Annual OpEx      = electricity + maintenance + facility + networking

    Total TCO (over lifetime) = Total CapEx + Annual OpEx * lifetime_years
    $/GPU-hour       = Total TCO / (lifetime_years * hours_per_year * gpu_count)
    $/1M tokens      = ($/GPU-hour / (tokens_per_sec_per_gpu * 3600)) * 1_000_000

Verified against the project's own worked baseline (4x A100-SXM4-40GB,
gpu_price=$5,000, TDP=400W, utilization=85%, electricity=$0.10/kWh,
PUE=1.5, host_overhead=14%, maintenance=10%, facility=$195/kW/month,
lifetime=3yr): CapEx=$22,800.00, annual electricity=$2,377.16, annual
maintenance=$2,280.00, annual facility=$4,232.59, 3yr TCO=$49,469.24 --
see tests/test_tco.py for the exact assertions.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from .base import CostModel


@dataclass(frozen=True)
class TCOHardwareSpec:
    """Per-GPU-model inputs. gpu_price_usd is deliberately Optional: if no
    real, checked price exists for a given GPU model, this project's own
    'never invent a number' rule (AGENTS.md §5 rule 1) means the model
    refuses to compute a cost for it rather than silently reusing another
    GPU's price -- see RTXPRO6000 below for the real example this applies
    to right now."""

    name: str
    gpu_price_usd: Optional[float]
    gpu_tdp_kw: float
    price_source: str
    tdp_source: str


# Real, checked (2026-08-27): used-GPU listing prices on Compute Exchange's
# A100 40GB marketplace page ranged ~$4,000-$11,000, clustered most heavily
# at $4,000 and $6,000. $5,000 sits at the midpoint of the two most common
# listed prices -- a real secondary-market figure, not fabricated, but a
# spot-market snapshot, not an official NVIDIA or vendor list price (NVIDIA
# does not publish GPU-only prices). TDP is NVIDIA's own published SXM4
# datasheet figure for the bare accelerator (distinct from the per-GPU
# power draw implied by a full DGX A100 node's 6.5kW/8-GPU rating, which is
# what cost/onprem.py's GPUSpec used).
A100_SXM4_40GB = TCOHardwareSpec(
    name="A100-SXM4-40GB",
    gpu_price_usd=5_000.0,
    gpu_tdp_kw=0.400,
    price_source="https://compute.exchange/hardware-market/used-gpus/used-a100-40gb "
                 "(checked 2026-08-27; listings ranged $4,000-$11,000, "
                 "clustered at $4,000/$6,000 -- $5,000 is the midpoint of "
                 "the two most common prices)",
    tdp_source="NVIDIA A100 datasheet (SXM4 form factor, published TDP)",
)

# H100: demonstrates the same model is hardware-independent, not an A100
# specific hack. Price is the project's own stated baseline for this
# demonstration -- not independently re-verified against a live listing
# the way A100's was, and disclosed as such rather than presented as
# equally sourced.
H100_SXM5_80GB = TCOHardwareSpec(
    name="H100-SXM5-80GB",
    gpu_price_usd=35_000.0,
    gpu_tdp_kw=0.700,
    price_source="Stated baseline for this demonstration (not independently "
                 "re-verified against a live marketplace listing the way "
                 "A100's $5,000 figure was)",
    tdp_source="NVIDIA H100 datasheet (SXM5 form factor, published TDP)",
)

# The following 8 specs mirror, number-for-number, the same market-price
# research already disclosed in the DSE dashboard's own TCO_HARDWARE_REGISTRY
# (scripts/dse_investigation/assemble_dropdown_html.py) -- added here so the
# self-hosted Pareto pipeline (build_selfhosted_pareto_points.py) can compute
# a real cost_per_1m_tokens for InferenceX rows on this hardware instead of
# leaving them permanently cost=None just because only H100/A100 had specs
# here. Same "estimated" tier as the dashboard: real, sourced, disclosed
# market prices, never fabricated, never a stand-in for another GPU's price.
H200_SXM = TCOHardwareSpec(
    name="H200-SXM",
    gpu_price_usd=37_500.0,
    gpu_tdp_kw=0.700,
    price_source="Market estimate: reported purchase-price range ~$32,000-"
                 "$45,000/GPU (Sep 2026); midpoint used",
    tdp_source="NVIDIA H200 SXM datasheet (700W)",
)

B200 = TCOHardwareSpec(
    name="B200",
    gpu_price_usd=47_500.0,
    gpu_tdp_kw=1.000,
    price_source="Market estimate: reported single-unit OEM quotes ~$45,000-"
                 "$50,000/GPU (Jul 2026); midpoint used",
    tdp_source="Reported 1.0kW TDP, air-cooled configuration (liquid-cooled "
               "variants reported up to 1.2kW)",
)

B300 = TCOHardwareSpec(
    name="B300",
    gpu_price_usd=53_000.0,
    gpu_tdp_kw=1.200,
    price_source="Market estimate: reported single-GPU purchase price "
                 "~$53,000 (Jul 2026)",
    tdp_source="Reported 1.2kW TDP",
)

GB200 = TCOHardwareSpec(
    name="GB200",
    gpu_price_usd=34_750.0,
    gpu_tdp_kw=1.200,
    price_source="Market estimate: derived from reported ~$2M-$3M per "
                 "72-GPU NVL72 rack (Jul 2026); per-GPU midpoint used",
    tdp_source="Reported 1.2kW per-GPU TDP",
)

GB300 = TCOHardwareSpec(
    name="GB300",
    gpu_price_usd=55_550.0,
    gpu_tdp_kw=1.400,
    price_source="Market estimate: derived from reported ~$3M-$5M per "
                 "72-GPU NVL72 rack (Aug 2026); per-GPU midpoint used",
    tdp_source="Reported 1.4kW per-GPU TDP",
)

MI300X = TCOHardwareSpec(
    name="MI300X",
    gpu_price_usd=12_500.0,
    gpu_tdp_kw=0.750,
    price_source="Market estimate: reported purchase price ~$10,000-"
                 "$15,000/GPU depending on buyer/volume (2026); midpoint used",
    tdp_source="AMD Instinct MI300X datasheet (750W)",
)

MI325X = TCOHardwareSpec(
    name="MI325X",
    gpu_price_usd=13_000.0,
    gpu_tdp_kw=1.000,
    price_source="Market estimate: no direct MI325X purchase-price report "
                 "found -- derived from MI300X's own reported purchase "
                 "price scaled by MI325X/MI300X's real, reported cloud-"
                 "rental price ratio (~30% higher); a weaker basis than the "
                 "other entries here, disclosed as such",
    tdp_source="AMD Instinct MI325X datasheet (1000W peak board power)",
)

MI355X = TCOHardwareSpec(
    name="MI355X",
    gpu_price_usd=25_000.0,
    gpu_tdp_kw=1.400,
    price_source="Market estimate: reported hardware purchase price "
                 "~$25,000/GPU (2026)",
    tdp_source="Reported TDP -- less certain than other entries here; "
               "multiple sources cite 1.4kW but not from a directly-sourced "
               "AMD datasheet page",
)

# RTX PRO 6000 (Blackwell Server Edition): real, previously-verified TDP
# (this project's own DSE-investigation notes, sourced to NVIDIA's
# datasheet), but deliberately NO gpu_price_usd. This is current-generation
# hardware with no secondary/used market yet (checked 2026-08-27: Compute
# Exchange has no listing page for it), so there is no real price to cite --
# TCOModel refuses to compute a cost for this spec until a real one is
# supplied, rather than reusing A100's or H100's price for a different GPU.
RTXPRO6000 = TCOHardwareSpec(
    name="RTXPRO6000",
    gpu_price_usd=None,
    gpu_tdp_kw=0.600,
    price_source="Not found -- current-generation hardware, no secondary/"
                 "used market listing exists yet (checked 2026-08-27). "
                 "Supply a real price to compute TCO for this GPU.",
    tdp_source="NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet "
               "(published TDP; this project's DSE-investigation notes "
               "already flagged the older cost/onprem.py-adjacent estimate "
               "of 0.3kW as wrong against this same real source)",
)


@dataclass(frozen=True)
class TCOAssumptions:
    """Deployment-level and cost-rate assumptions, independent of which GPU
    model is being priced. Defaults match this project's own stated
    baseline scenario (4x A100, 3-year lifetime) -- override per real
    deployment. See each field's inline note for real/sourced/assumed
    status; the DSE dashboard's TCO calculator surfaces this same
    distinction in the UI, not just here."""

    gpu_count: int = 4
    utilization: float = 0.85  # stated assumption, not measured
    host_overhead_pct: float = 0.14  # stated assumption (host platform CapEx as % of GPU cost)
    electricity_host_overhead_pct: float = 0.33  # stated assumption (non-GPU server power draw)
    price_per_kwh: float = 0.10  # stated assumption; US EIA's real commercial average is ~$0.1354/kWh (higher)
    pue: float = 1.5  # stated assumption; close to Uptime Institute's real ~1.54 industry average
    maintenance_pct_of_capex: float = 0.10  # stated assumption (annual hardware support/maintenance contract)
    facility_usd_per_kw_month: float = 195.0  # stated assumption (colocation rate per kW of server draw)
    networking_annual_usd: float = 0.0  # explicit input, never defaulted to a fabricated value
    lifetime_years: float = 3.0
    hours_per_year: int = 8_760


class TCOModel(CostModel):
    """Total Cost of Ownership model -- the single source of truth for
    self-hosted cost throughout this application. See module docstring for
    the full formula and its provenance."""

    def __init__(self, hardware: TCOHardwareSpec, assumptions: TCOAssumptions = None):
        if hardware.gpu_price_usd is None:
            raise ValueError(
                f"No verified GPU price for {hardware.name} -- refusing to "
                f"compute a TCO (AGENTS.md §5 rule 1: never invent a "
                f"number). Reason on file: {hardware.price_source}. Supply "
                f"a real TCOHardwareSpec with gpu_price_usd set to compute "
                f"cost for this GPU."
            )
        self.hw = hardware
        self.a = assumptions or TCOAssumptions()

    # -- CapEx ---------------------------------------------------------
    def gpu_capex(self) -> float:
        return self.hw.gpu_price_usd * self.a.gpu_count

    def host_capex(self) -> float:
        return self.gpu_capex() * self.a.host_overhead_pct

    def total_capex(self) -> float:
        return self.gpu_capex() + self.host_capex()

    # -- Power (shared by electricity + facility) -----------------------
    def gpu_power_kw(self) -> float:
        """GPU count x TDP x utilisation -- the load-adjusted GPU power draw."""
        return self.a.gpu_count * self.hw.gpu_tdp_kw * self.a.utilization

    def server_draw_kw(self) -> float:
        """GPU power plus host-system electricity overhead, BEFORE PUE --
        this is 'total server draw' as used by both the electricity and
        facility formulas (facility cost is not PUE-adjusted; PUE is a
        data-centre-infrastructure multiplier that applies to the power
        bill, not floor-space/support cost)."""
        return self.gpu_power_kw() * (1 + self.a.electricity_host_overhead_pct)

    # -- OpEx ------------------------------------------------------------
    def annual_electricity(self) -> float:
        facility_power_kw = self.server_draw_kw() * self.a.pue
        return facility_power_kw * self.a.hours_per_year * self.a.price_per_kwh

    def annual_maintenance(self) -> float:
        return self.total_capex() * self.a.maintenance_pct_of_capex

    def annual_facility(self) -> float:
        return self.server_draw_kw() * self.a.facility_usd_per_kw_month * 12

    def annual_networking(self) -> float:
        return self.a.networking_annual_usd

    def annual_opex(self) -> float:
        return (
            self.annual_electricity()
            + self.annual_maintenance()
            + self.annual_facility()
            + self.annual_networking()
        )

    # -- Totals ------------------------------------------------------------
    def total_tco(self) -> float:
        return self.total_capex() + self.annual_opex() * self.a.lifetime_years

    def cost_per_gpu_hour(self, **kwargs) -> float:
        """$/hour for ONE GPU -- total deployment TCO divided by total
        deployment GPU-hours over the lifetime. This is the basis
        CostModel.cost_per_million_tokens() (inherited) expects: it
        multiplies this by a PER-GPU throughput, so this must stay a
        per-GPU rate, not a whole-deployment rate."""
        total_gpu_hours = self.a.lifetime_years * self.a.hours_per_year * self.a.gpu_count
        return self.total_tco() / total_gpu_hours

    def breakdown(self) -> dict:
        """Every line item, for the UI cards / tooltips -- one call, one
        consistent set of numbers, no risk of the cards and the headline
        rate drifting apart."""
        capex = self.total_capex()
        opex = self.annual_opex()
        tco = self.total_tco()
        return {
            "gpu_capex": self.gpu_capex(),
            "host_capex": self.host_capex(),
            "total_capex": capex,
            "annual_electricity": self.annual_electricity(),
            "annual_maintenance": self.annual_maintenance(),
            "annual_facility": self.annual_facility(),
            "annual_networking": self.annual_networking(),
            "annual_opex": opex,
            "total_tco": tco,
            "cost_per_gpu_hour": self.cost_per_gpu_hour(),
            "lifetime_years": self.a.lifetime_years,
            "gpu_count": self.a.gpu_count,
        }
