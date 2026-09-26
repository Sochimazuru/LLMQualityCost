"""Shared constants used by pipeline.py.

Originally defined in a research script (research/deep_questions/analysis.py in
the pre-cleanup repo) that pipeline.py imported only to reach these four
values -- importing that module also executed its own top-level CSV reads as a
side effect, which is why it's been lifted out here instead of copied wholesale.
The research script's own Q1-Q8 analyses are not part of this pipeline and were
not carried into this repo.
"""

# 1K input / 1K output reference-workload convention for commercial per-token
# cost. Used ONLY by the "short_input" commercial-cost mode (the pre-same-shape-
# correction scenario kept as an appendix contrast, see docs/RESULTS.md's
# correction section) -- NOT used by the same-shape (upper_a / lower_b) pricing,
# which prices commercial input at each model's own measured input/output token
# ratio instead of this fixed placeholder.
REF_INPUT_TOKENS = 1000

# Per-hardware TDP (kW), needed by TCOHardwareSpec but not stored in
# hardware_price_selection.csv.
TDP_KW = {
    "H100": 0.700, "H200": 0.700, "B200": 1.000, "B300": 1.200, "GB200": 1.200,
    "GB300": 1.400, "MI300X": 0.750, "MI325X": 1.000, "MI355X": 1.400, "RTXPRO6000": 0.600,
}

# Per-hardware host-overhead override (fraction), where the default TCOAssumptions
# value doesn't apply.
HOST_OVERHEAD_OVERRIDE = {"GB200": 0.0, "GB300": 0.0}

SECONDS_PER_MONTH = 30 * 24 * 3600
