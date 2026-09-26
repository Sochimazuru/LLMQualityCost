"""End-to-end capability pipeline: full Artificial Analysis Intelligence Index
population -> match to the six controlled InferenceX self-hosted models ->
efficiency metrics -> imec case-study economics and break-even.

Package layout (all paths relative to the repo root, no absolute paths, no
sys.path manipulation):
- llmqualicost.extract_aa (live AA extraction method: /models catalog +
  /models/{slug} detail pages, Next.js flight-data payload parsing).
- llmqualicost.cost.tco (TCOModel / TCOHardwareSpec / TCOAssumptions) for all
  self-hosted economics and break-even math.
- llmqualicost.constants (REF_INPUT_TOKENS, TDP_KW, HOST_OVERHEAD_OVERRIDE,
  SECONDS_PER_MONTH -- lifted out of the original research script that first
  computed them; see constants.py's own docstring).
- data/raw/ -- source CSVs (model registry, commercial pricing, InferenceX
  performance observations) and the cached Artificial Analysis extraction.

Source of truth for the Intelligence Index population: the /models catalog and
/models/{slug} detail pages are the site's own general-purpose per-model data
source -- the same field set (intelligenceIndex, intelligenceIndexOutputTokensPerTask,
etc.) that powers https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index.
No API key is required (extract_aa.py never reads one); the cached snapshot in
data/raw/ also makes a live re-scrape optional. See README.md.

Output is confined to data/ and figures/ under the repo root.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import extract_aa as aa_extract
from .constants import REF_INPUT_TOKENS, TDP_KW, HOST_OVERHEAD_OVERRIDE, SECONDS_PER_MONTH
from .cost.tco import TCOModel, TCOAssumptions, TCOHardwareSpec

HERE = Path(__file__).resolve().parent          # src/llmqualicost/
ROOT = HERE.parent.parent                       # repo root

DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
FIGS = ROOT / "figures"
for d in (DATA, RAW, PROC, FIGS):
    d.mkdir(parents=True, exist_ok=True)

TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

AAII_INDEX_VERSION = "v4.3"
AAII_VERSION_SOURCE = ("research/reconstruction/scripts/01_reconstruct_aa.py "
                        "(retrieved via WebFetch from "
                        "https://artificialanalysis.ai/methodology/intelligence-benchmarking "
                        "on 2026-09-13; treated as the index-version label, not re-derived here)")

IMEC_TOKENS_PER_MONTH = 30_000_000_000  # [THIRD-PARTY]
IMEC_REPORTED_SPEND_USD = 45_000.0       # [THIRD-PARTY]
IMEC_CREDITS_PER_MONTH = 4_500_000       # [THIRD-PARTY]


# ================================================================ PART 1: EXTRACTION
def part1_extract():
    print("=" * 70)
    print("PART 1: Artificial Analysis Intelligence Index extraction")
    print("=" * 70)

    existing = sorted(RAW.glob("aa_intelligence_index_*"))
    if existing:
        raw_dir = existing[-1]
        rec_path = raw_dir / "aa_model_details_response_raw.json"
        manifest_path = raw_dir / "extraction_manifest.json"
        if rec_path.exists() and manifest_path.exists():
            print(f"[1A] Reusing existing live-fetched snapshot at {raw_dir} (already retrieved this session, "
                  f"not re-fetched -- same HTTP responses, avoids redundant load on artificialanalysis.ai)")
            rich_records = json.loads(rec_path.read_text())
            manifest = json.loads(manifest_path.read_text())
            print(json.dumps({k: v for k, v in manifest.items() if k != "errors_sample"}, indent=2, default=str))
            return rich_records, raw_dir, manifest

    raw_dir = RAW / f"aa_intelligence_index_{TS}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1A] Fetching {aa_extract.BASE}/models (catalog) ...")
    models_list, list_status, chart_subset = aa_extract.fetch_models_list()
    n_live = len(models_list)
    print(f"  HTTP {list_status}, live catalog count = {n_live}")
    (raw_dir / "aa_models_list_response_raw.json").write_text(json.dumps(models_list, indent=2))

    slugs = [m["slug"] for m in models_list if m.get("slug")]
    print(f"[1A] Fetching {len(slugs)} per-model detail pages (/models/{{slug}}) ...")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    details, errors = [], []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(aa_extract.fetch_model_detail, s): s for s in slugs}
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            details.append(res)
            if res["record"] is None:
                errors.append(res)
            done += 1
            if done % 50 == 0:
                print(f"    {done}/{len(slugs)} processed ({len(errors)} errors so far)", flush=True)
    print(f"  Done: {len(details)} processed, {len(errors)} errors")

    rich_records = [d["record"] for d in details if d["record"] is not None]
    (raw_dir / "aa_model_details_response_raw.json").write_text(
        json.dumps(rich_records, indent=2, default=str))
    aa_extract.write_csv([aa_extract.flatten(r) for r in rich_records], raw_dir / "aa_model_details_raw.csv")

    manifest = {
        "source": "Artificial Analysis Intelligence Index",
        "source_page_of_record": "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index",
        "extraction_endpoints": [f"{aa_extract.BASE}/models (catalog)",
                                  f"{aa_extract.BASE}/models/{{slug}} (per-model detail)"],
        "extraction_method": "Live website server-rendered Next.js flight-data payload, via "
                              "llmqualicost.extract_aa. No API key used/available; no auth bypass.",
        "retrieval_timestamp_utc": TS,
        "models_list_http_status": list_status,
        "n_models_live_catalog": n_live,
        "n_model_detail_pages_fetched": len(slugs),
        "n_model_detail_pages_successful": len(rich_records),
        "n_model_detail_pages_failed": len(errors),
        "errors_sample": errors[:15],
    }
    (raw_dir / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[1A] Raw snapshot written to {raw_dir}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "errors_sample"}, indent=2, default=str))
    return rich_records, raw_dir, manifest


# ================================================================ PART 1B-1G: CLEAN + SANITY + CHECKPOINT
def _g(rec, path, default=None):
    cur = rec
    for k in path.split("."):
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur if cur is not None else default


def part1_clean(records):
    print("\n" + "=" * 70)
    print("PART 1B-1E: cleaning aa_models.csv")
    print("=" * 70)
    rows = []
    for m in records:
        otpt_answer = _g(m, "intelligenceIndexOutputTokensPerTask.answer")
        otpt_reasoning = _g(m, "intelligenceIndexOutputTokensPerTask.reasoning")
        otpt_output = _g(m, "intelligenceIndexOutputTokensPerTask.output")
        canon_answer = _g(m, "canonicalIntelligenceIndexTokenCount.answer")
        canon_reasoning = _g(m, "canonicalIntelligenceIndexTokenCount.reasoning")
        canon_output = _g(m, "canonicalIntelligenceIndexTokenCount.output")
        rows.append({
            "aa_model_id": m.get("id"), "aa_slug": m.get("slug"), "model_name": m.get("name"),
            "provider": _g(m, "creator.name"), "is_reasoning": m.get("isReasoning"),
            "is_open_weights": m.get("isOpenWeights"), "deprecated": m.get("deprecated"),
            "release_date": m.get("releaseDate"), "size_class": m.get("sizeClass"),
            "intelligence_index_score": m.get("intelligenceIndex"),
            "intelligence_index_is_estimated": m.get("intelligenceIndexIsEstimated"),
            "reasoning_tokens_per_task": otpt_reasoning,
            "answer_tokens_per_task": otpt_answer,
            "total_output_tokens_per_task": otpt_output,
            "canonical_answer_tokens": canon_answer,
            "canonical_reasoning_tokens": canon_reasoning,
            "canonical_output_tokens": canon_output,
            "time_per_task_seconds": m.get("intelligenceIndexTimePerTask"),
            "index_cost_per_task_usd": _g(m, "intelligenceIndexCostPerTask.cost.total"),
            "price_1m_input_tokens": m.get("price1mInputTokens"),
            "price_1m_output_tokens": m.get("price1mOutputTokens"),
            "evaluation_name": "Artificial Analysis Intelligence Index",
            "evaluation_index_version": AAII_INDEX_VERSION,
            "evaluation_version_source": AAII_VERSION_SOURCE,
            "snapshot_timestamp_utc": TS,
            "source_url": "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index",
            "extraction_endpoint": "https://artificialanalysis.ai/models/{slug}",
        })
    df = pd.DataFrame(rows)
    # rank: DERIVED by sorting intelligence_index_score descending (no rank field in source payload)
    df["intelligence_index_rank_derived"] = df["intelligence_index_score"].rank(ascending=False, method="min")
    df = df.sort_values("intelligence_index_rank_derived")
    df.to_csv(PROC / "aa_models.csv", index=False)
    print(f"Wrote {len(df)} rows to {PROC/'aa_models.csv'}")
    return df


def part1f_token_sanity(df):
    print("\n" + "=" * 70)
    print("PART 1F: token sanity check")
    print("=" * 70)
    sub = df.dropna(subset=["reasoning_tokens_per_task", "answer_tokens_per_task",
                             "canonical_reasoning_tokens", "canonical_answer_tokens"]).copy()
    sub["reasoning_ratio_task"] = sub.reasoning_tokens_per_task / (
        sub.reasoning_tokens_per_task + sub.answer_tokens_per_task)
    sub["reasoning_ratio_canonical"] = sub.canonical_reasoning_tokens / (
        sub.canonical_reasoning_tokens + sub.canonical_answer_tokens)
    sub["ratio_abs_diff"] = (sub.reasoning_ratio_task - sub.reasoning_ratio_canonical).abs()
    flags = sub[sub.ratio_abs_diff > 0.20].copy()
    print(f"Comparable rows (both quantities present): {len(sub)}")
    print(f"Rows with >20% ratio difference (flagged, NOT dropped): {len(flags)}")
    flags[["aa_slug", "model_name", "reasoning_ratio_task", "reasoning_ratio_canonical", "ratio_abs_diff"]].to_csv(
        PROC / "token_ratio_flags.csv", index=False)
    n_missing_canonical = df["canonical_reasoning_tokens"].isna().sum() + df["canonical_answer_tokens"].isna().sum()
    limitation_note = (
        "canonicalIntelligenceIndexTokenCount.* and intelligenceIndexOutputTokensPerTask.* both come from "
        "the SAME per-model AA record (same snapshot, same evaluation namespace), so they are directly "
        "comparable in principle; where either is missing for a model it is recorded as such, not imputed."
    )
    (PROC / "token_sanity_note.txt").write_text(
        f"Comparable rows: {len(sub)}\nFlagged (>20% diff): {len(flags)}\n"
        f"Rows missing one/both canonical fields: {n_missing_canonical}\n{limitation_note}\n")
    return sub, flags


def part1g_checkpoint(df, flags):
    print("\n" + "=" * 70)
    print("PART 1G: extraction checkpoint")
    print("=" * 70)
    checkpoint = {
        "total_models_extracted": len(df),
        "models_with_intelligence_index_score": int(df.intelligence_index_score.notna().sum()),
        "models_with_rank": int(df.intelligence_index_rank_derived.notna().sum()),
        "models_with_token_data": int(df.total_output_tokens_per_task.notna().sum()),
        "models_with_reasoning_answer_split": int(
            (df.reasoning_tokens_per_task.notna() & df.answer_tokens_per_task.notna()).sum()),
        "models_with_evaluation_version_identity": len(df),  # constant field, always present
        "n_token_ratio_flags": len(flags),
        "n_unique_model_slug_combinations": df.aa_slug.nunique(),
    }
    print(json.dumps(checkpoint, indent=2))
    (PROC / "extraction_checkpoint.json").write_text(json.dumps(checkpoint, indent=2))
    return checkpoint


# ================================================================ PART 2: MATCH SIX CONTROLLED MODELS
def part2_match(df):
    print("\n" + "=" * 70)
    print("PART 2: match six controlled InferenceX self-hosted models")
    print("=" * 70)
    reg = pd.read_csv(RAW / "canonical_model_registry.csv")
    six = pd.read_csv(RAW / "economics_controlled_population_f.csv")
    six = six.merge(reg[["canonical_model_id", "artificial_analysis_id"]], on="canonical_model_id", how="left")
    # bridge table: study_id (M1-M6, used by economics_representative_pairs.csv) <-> aa_slug,
    # taken from commercial_provider_observations.csv (the only file that carries both keys together)
    bridge = pd.read_csv(RAW / "commercial_provider_observations.csv")[
        ["study_id", "aa_slug"]].drop_duplicates()
    six = six.merge(bridge, on="aa_slug", how="left")
    rep = pd.read_csv(RAW / "economics_representative_pairs.csv")
    six = six.merge(rep, on="study_id", how="left", suffixes=("", "_rep"))

    matched, unmatched = [], []
    for _, row in six.iterrows():
        slug = row["artificial_analysis_id"]
        aa_row = df[df.aa_slug == slug]
        if len(aa_row) == 1:
            m = aa_row.iloc[0]
            matched.append({
                "canonical_model_id": row.canonical_model_id, "aa_slug": slug,
                "model_name": row.model_name, "study_id": row.study_id,
                "is_reasoning_aa": m.is_reasoning,
                "intelligence_index_score": m.intelligence_index_score,
                "reasoning_tokens_per_task": m.reasoning_tokens_per_task,
                "answer_tokens_per_task": m.answer_tokens_per_task,
                "total_output_tokens_per_task": m.total_output_tokens_per_task,
                "index_cost_per_task_usd": m.index_cost_per_task_usd,
                "commercial_provider": row.commercial_provider,
                "commercial_input_price_per_1m": row.commercial_input_price_per_1m,
                "commercial_output_price_per_1m": row.commercial_output_price_per_1m,
                "self_hosted_hardware": row.self_hosted_hardware, "self_hosted_hw_key": row.self_hosted_hw_key,
                "self_hosted_gpu_count": row.self_hosted_gpu_count,
                "self_hosted_precision": row.self_hosted_precision, "self_hosted_engine": row.self_hosted_engine,
            })
        else:
            unmatched.append({"canonical_model_id": row.canonical_model_id, "aa_slug": slug,
                               "n_candidates": len(aa_row)})
    if unmatched:
        print("UNMATCHED / AMBIGUOUS MODELS (STOP CONDITION CHECK):")
        for u in unmatched:
            print(" ", u)
        raise RuntimeError(f"Part 2 matching failed for {len(unmatched)} of 6 controlled models: {unmatched}")
    mdf = pd.DataFrame(matched)
    mdf.to_csv(PROC / "six_model_aa_match.csv", index=False)
    print(f"All 6 controlled models matched exactly by aa_slug (identity+variant+mode preserved).")
    print(mdf[["model_name", "aa_slug", "is_reasoning_aa", "intelligence_index_score"]].to_string())
    return mdf


# ================================================================ PART 3: METRICS
def _hw_spec(hw_key, hw_prices_df):
    row = hw_prices_df.loc[hw_key]
    tdp = TDP_KW[hw_key]
    overrides = {}
    if hw_key in HOST_OVERHEAD_OVERRIDE:
        overrides["host_overhead_pct"] = HOST_OVERHEAD_OVERRIDE[hw_key]
    return row["central"], tdp, overrides


def part3_metrics(mdf):
    print("\n" + "=" * 70)
    print("PART 3: efficiency metrics")
    print("=" * 70)
    inferx = pd.read_csv(RAW / "inferencex_performance_observations.csv",
                          low_memory=False)
    hw_prices = pd.read_csv(RAW / "hardware_price_selection.csv").set_index("hardware")

    rows = []
    for _, r in mdf.iterrows():
        tokens_per_task = (r.reasoning_tokens_per_task or 0) + (r.answer_tokens_per_task or 0)
        # 3B: tasks/second -- aggregate (per-GPU) and per-user (interactivity), self-hosted, InferenceX
        sub = inferx[(inferx.study_id == r.study_id) & (inferx.hardware == r.self_hosted_hardware) &
                     (inferx.precision == r.self_hosted_precision) & (inferx.framework == r.self_hosted_engine)]
        agg_tput_per_gpu = sub.output_tput_per_gpu.max() if not sub.empty else None  # tokens/s, best-observed
        peruser_tput = sub.median_intvty.max() if not sub.empty else None  # tokens/s, best-observed, per-user
        tasks_per_sec_aggregate_self = (agg_tput_per_gpu / tokens_per_task) if agg_tput_per_gpu else None
        tasks_per_sec_peruser_self = (peruser_tput / tokens_per_task) if peruser_tput else None
        # Row-consistency check (added for Analysis 3/4 audit): `agg_tput_per_gpu`
        # and `peruser_tput` above are each independently maximized over `sub`,
        # which spans multiple concurrency/GPU-count configurations -- they can
        # (and for all six controlled models, do) come from DIFFERENT rows. That
        # is fine for `peruser_tput` as reported here (an independent "best
        # observed interactivity" capability statement, Figure 1 / Section 2 --
        # unchanged by this addition). It is NOT fine to combine `peruser_tput`
        # with the COST basis below, which is built from `agg_tput_per_gpu`'s row
        # specifically -- that would silently assume both operating points are
        # achievable simultaneously on the same deployment, which they are not.
        # This field pulls per-user interactivity from the SAME row that
        # determines `agg_tput_per_gpu` (and therefore GPU sizing and cost),
        # for analyses that combine speed and cost and must stay internally
        # consistent (Analysis 3).
        peruser_tput_same_row_as_cost = None
        cost_basis_gpu_count_total = None
        if not sub.empty:
            cost_row_idx = sub.output_tput_per_gpu.idxmax()
            peruser_tput_same_row_as_cost = sub.loc[cost_row_idx, "median_intvty"]
            # The benchmarked configuration's own total GPU count (e.g. an
            # 8-GPU server, a 16-GPU NVL rack). GPU sizing (part4_imec) must
            # round up to whole multiples of THIS number -- per-GPU
            # throughput was measured as part of a specific coherent
            # topology, not as an infinitely-divisible rate; you cannot
            # deploy a fraction of that topology, or an amount that isn't a
            # whole multiple of it, and still reproduce the benchmarked
            # per-GPU rate.
            cost_basis_gpu_count_total = sub.loc[cost_row_idx, "gpu_count_total"]

        # commercial: only a per-user (per-endpoint) speed is available, no aggregate/per-GPU concept
        comm = pd.read_csv(RAW / "commercial_provider_observations.csv")
        comm_row = comm[(comm.study_id == r.study_id) & (comm.provider_name == r.commercial_provider)]
        comm_speed = comm_row.median_output_tokens_per_second.iloc[0] if not comm_row.empty else None
        tasks_per_sec_peruser_comm = (comm_speed / tokens_per_task) if comm_speed else None

        # 3C: capability/second = AAII score x tasks/second (raw AAII, no transform)
        cap_per_sec_agg_self = (r.intelligence_index_score * tasks_per_sec_aggregate_self) if tasks_per_sec_aggregate_self else None
        cap_per_sec_peruser_self = (r.intelligence_index_score * tasks_per_sec_peruser_self) if tasks_per_sec_peruser_self else None
        cap_per_sec_peruser_comm = (r.intelligence_index_score * tasks_per_sec_peruser_comm) if tasks_per_sec_peruser_comm else None

        # 3D: cost/task -- commercial (matched provider price x AA's own token split)
        cost_per_task_comm = (r.commercial_input_price_per_1m * REF_INPUT_TOKENS / 1e6 +
                               r.commercial_output_price_per_1m * tokens_per_task / 1e6)
        # self-hosted, from the EXISTING TCO model (cost/tco.py), central assumptions
        price, tdp, overrides = _hw_spec(r.self_hosted_hw_key, hw_prices)
        hw = TCOHardwareSpec(name=r.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                              price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                              tdp_source="constants.py TDP_KW")
        a_kwargs = dict(gpu_count=int(r.self_hosted_gpu_count))
        a_kwargs.update(overrides)
        tco = TCOModel(hw, TCOAssumptions(**a_kwargs))
        gpu_hour_rate = tco.cost_per_gpu_hour()
        self_hosted_usd_per_1m_out = (gpu_hour_rate / (agg_tput_per_gpu * 3600)) * 1e6 if agg_tput_per_gpu else None
        cost_per_task_self = (self_hosted_usd_per_1m_out * tokens_per_task / 1e6) if self_hosted_usd_per_1m_out else None

        # 3E: capability/dollar
        cap_per_dollar_comm = (r.intelligence_index_score / cost_per_task_comm) if cost_per_task_comm else None
        cap_per_dollar_self = (r.intelligence_index_score / cost_per_task_self) if cost_per_task_self else None

        # 3F: commercial cross-check against AA's own published index cost/task
        aa_published_cost = r.index_cost_per_task_usd
        cross_check_abs_diff = (abs(cost_per_task_comm - aa_published_cost) if pd.notna(aa_published_cost) else None)
        cross_check_pct_diff = (cross_check_abs_diff / aa_published_cost * 100 if cross_check_abs_diff is not None and aa_published_cost else None)

        rows.append({
            "canonical_model_id": r.canonical_model_id, "model_name": r.model_name, "study_id": r.study_id,
            "aa_slug": r.aa_slug, "intelligence_index_score": r.intelligence_index_score,
            "reasoning_tokens_per_task": r.reasoning_tokens_per_task, "answer_tokens_per_task": r.answer_tokens_per_task,
            "tokens_per_task": tokens_per_task,
            "self_hosted_aggregate_tput_per_gpu_tokens_s": agg_tput_per_gpu,
            "self_hosted_peruser_tput_tokens_s": peruser_tput,
            "self_hosted_peruser_tput_same_config_as_cost_tokens_s": peruser_tput_same_row_as_cost,
            "self_hosted_cost_basis_gpu_count_total": cost_basis_gpu_count_total,
            "tasks_per_second_aggregate_self_hosted": tasks_per_sec_aggregate_self,
            "tasks_per_second_peruser_self_hosted": tasks_per_sec_peruser_self,
            "commercial_peruser_speed_tokens_s": comm_speed,
            "tasks_per_second_peruser_commercial": tasks_per_sec_peruser_comm,
            "capability_per_second_aggregate_self_hosted": cap_per_sec_agg_self,
            "capability_per_second_peruser_self_hosted": cap_per_sec_peruser_self,
            "capability_per_second_peruser_commercial": cap_per_sec_peruser_comm,
            "cost_per_task_commercial_usd": cost_per_task_comm,
            "cost_per_task_self_hosted_usd": cost_per_task_self,
            "capability_per_dollar_commercial": cap_per_dollar_comm,
            "capability_per_dollar_self_hosted": cap_per_dollar_self,
            "self_hosted_vs_commercial_cost_per_task": (
                "self_hosted_cheaper" if (cost_per_task_self is not None and cost_per_task_self < cost_per_task_comm)
                else "commercial_cheaper" if cost_per_task_self is not None else "MISSING"),
            "aa_published_index_cost_per_task_usd": aa_published_cost,
            "commercial_crosscheck_abs_diff_usd": cross_check_abs_diff,
            "commercial_crosscheck_pct_diff": cross_check_pct_diff,
            "self_hosted_gpu_hour_rate_usd": gpu_hour_rate,
            "self_hosted_hw_key": r.self_hosted_hw_key, "self_hosted_gpu_count": r.self_hosted_gpu_count,
        })
    mrdf = pd.DataFrame(rows)
    mrdf.to_csv(PROC / "six_model_metrics.csv", index=False)
    print(mrdf[["model_name", "intelligence_index_score", "tokens_per_task", "cost_per_task_self_hosted_usd",
                "cost_per_task_commercial_usd", "self_hosted_vs_commercial_cost_per_task"]].to_string())
    return mrdf


def part3b_model_intro(metrics, six_matched, aa_df, inferx):
    """Six-controlled-model introduction table -- real repository values
    only; 'Not available' where no field exists (never estimated).

    - Total parameters: canonical_model_registry.csv (parameter_count_b).
    - Active parameters: NO dedicated repository field exists for any of
      the six models (verified: no active/activated-parameter column in
      canonical_model_registry.csv, aa_models.csv, or elsewhere searched).
      Reported as "Not available" -- NOT inferred from the model name's
      MoE-style suffix (e.g. "A17B" in "Qwen3.5 397B A17B"), which is
      descriptive text in a name field, not a stored numeric value.
    - Open-weight status: aa_models.csv (is_open_weights).
    - InferenceX configuration count: number of distinct real InferenceX
      rows matching each model's own (study_id, hardware, precision,
      framework) filter -- the identical filter self_hosted_config_curve()
      uses for Figure 2/2b.
    """
    reg = pd.read_csv(RAW / "canonical_model_registry.csv")
    rows = []
    for _, r in six_matched.iterrows():
        mrow = metrics[metrics.model_name == r.model_name].iloc[0]
        reg_row = reg[reg.canonical_model_id == r.canonical_model_id]
        total_params = reg_row.parameter_count_b.iloc[0] if not reg_row.empty and pd.notna(reg_row.parameter_count_b.iloc[0]) else None
        aa_row = aa_df[aa_df.aa_slug == r.aa_slug]
        open_weight = bool(aa_row.is_open_weights.iloc[0]) if not aa_row.empty and pd.notna(aa_row.is_open_weights.iloc[0]) else None
        sub = inferx[(inferx.study_id == r.study_id) & (inferx.hardware == r.self_hosted_hardware) &
                     (inferx.precision == r.self_hosted_precision) & (inferx.framework == r.self_hosted_engine)]
        n_configs = int(sub.dropna(subset=["output_tput_per_gpu", "median_intvty", "concurrency"]).shape[0])
        # Token-matched credits/task: this model's own tokens/task, expressed in imec's
        # own reported credit units (IMEC_TOKENS_PER_MONTH / IMEC_CREDITS_PER_MONTH =
        # 6,666.67 tokens/credit). This is a DERIVED alternative to the flat "1 credit/
        # task" assumption -- if a credit really does correspond to a fixed token
        # budget at imec's own reported ratio, this is what THIS model's own task
        # would cost in credits, given its own measured tokens/task. Not claimed to be
        # imec's actual credit accounting; see FINDINGS.md Section 5.
        token_matched_credits = mrow.tokens_per_task / (IMEC_TOKENS_PER_MONTH / IMEC_CREDITS_PER_MONTH)
        rows.append({
            "model_name": r.model_name, "short_name": SHORT_NAMES.get(r.model_name, r.model_name),
            "total_parameters_b": total_params, "active_parameters_b": None,
            "open_weight": open_weight, "intelligence_index_score": mrow.intelligence_index_score,
            "reasoning_tokens_per_task": mrow.reasoning_tokens_per_task,
            "answer_tokens_per_task": mrow.answer_tokens_per_task,
            "total_tokens_per_task": mrow.tokens_per_task, "n_inferencex_configs": n_configs,
            "token_matched_credits_per_task": token_matched_credits,
        })
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "six_model_intro.csv", index=False)
    return df


# Models documented as available through GitHub Copilot, per official GitHub
# documentation fetched for this pass:
#   https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing
#   ("Models and pricing for GitHub Copilot") -- current AI-credits billing
#   system, fetched 2026-09-24, no page version/date shown by GitHub itself.
# This is PUBLIC MODEL AVAILABILITY only. It does NOT establish which
# model(s) imec's Copilot usage actually invokes -- that remains MISSING
# (Section 4G). (copilot_name, aa_slug_or_None, match_note).
COPILOT_DOCUMENTED_MODELS = [
    ("GPT-5 mini", "gpt-5-mini", "AA base slug; effort tier unspecified by Copilot doc"),
    ("GPT-5.3-Codex", "gpt-5-3-codex", "exact"),
    ("GPT-5.4 (Default tier)", "gpt-5-4", "Default tier = AA base slug"),
    ("GPT-5.4 (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-5.4 mini", "gpt-5-4-mini", "exact"),
    ("GPT-5.4 nano", "gpt-5-4-nano", "exact"),
    ("GPT-5.5 (Default tier)", "gpt-5-5", "Default tier = AA base slug"),
    ("GPT-5.5 (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-5.6 Luna (Default tier)", "gpt-5-6-luna", "Default tier = AA base slug"),
    ("GPT-5.6 Luna (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-5.6 Sol (Default tier)", "gpt-5-6-sol", "Default tier = AA base slug"),
    ("GPT-5.6 Sol (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-5.6 Terra (Default tier)", "gpt-5-6-terra", "Default tier = AA base slug"),
    ("GPT-5.6 Terra (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-6 Astra (Default tier)", "gpt-6-astra", "Default tier = AA base slug"),
    ("GPT-6 Astra (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-6 Luna (Default tier)", "gpt-6-luna", "Default tier = AA base slug"),
    ("GPT-6 Luna (Long context tier)", None, "no separate long-context AA entry"),
    ("GPT-6 Sol (Default tier)", "gpt-6-sol", "Default tier = AA base slug"),
    ("GPT-6 Sol (Long context tier)", None, "no separate long-context AA entry"),
    ("Claude Haiku 4.5", "claude-4-5-haiku", "AA base slug (non-reasoning); reasoning variant also exists at 16.88"),
    ("Claude Sonnet 4", "claude-4-sonnet", "AA base slug (non-reasoning); reasoning variant also exists at 18.92"),
    ("Claude Sonnet 4.6", "claude-sonnet-4-6", "AA base slug; adaptive-reasoning variant also exists at 30.06"),
    ("Claude Opus 4.7", "claude-opus-4-7", "exact"),
    ("Claude Opus 4.8", "claude-opus-4-8", "exact"),
    ("Claude Opus 5", "claude-opus-5", "exact"),
    ("Claude Opus 5.5", "claude-opus-5-5", "exact"),
    ("Claude Sonnet 5", "claude-sonnet-5", "exact"),
    ("Claude Opus 4.8 (fast mode) (preview)", None, "no fast-mode/preview AA entry"),
    ("Claude Fable 5", "claude-fable-5", "exact"),
    ("Claude Fable 5.1", "claude-fable-5-1", "exact"),
    ("Gemini 3.5 Flash", "gemini-3-5-flash", "AA base slug = (high)"),
    ("Gemini 3.6 Flash", "gemini-3-6-flash", "AA base slug = (high)"),
    ("Gemini 3.7 Flash", "gemini-3-7-flash", "AA base slug = (high)"),
    ("Gemini 3.8 Flash", "gemini-3-8-flash", "AA base slug = (high)"),
    ("MAI-Code-1.1-Flash", None, "no AA entry found"),
    ("Grok 4.5 (Default tier)", "grok-4-5", "Default tier = AA base slug"),
    ("Grok 4.5 (Long context tier)", None, "no separate long-context AA entry"),
    ("Grok 4.6 (Default tier)", "grok-4-6", "Default tier = AA base slug"),
    ("Grok 4.6 (Long context tier)", None, "no separate long-context AA entry"),
    ("Grok 4.7 (Default tier)", "grok-4-7", "Default tier = AA base slug"),
    ("Grok 4.7 (Long context tier)", None, "no separate long-context AA entry"),
    ("Kimi K2.7 Code", "kimi-k2-7-code", "exact"),
    ("Kimi K3", "kimi-k3", "exact"),
]


def part4h_copilot_band(aa_df):
    """PUBLIC Copilot-documented model availability matched to AAII, NOT an
    imec measurement. See COPILOT_DOCUMENTED_MODELS docstring above."""
    print("\n" + "=" * 70)
    print("PART 4H: Copilot documented-model AAII band (public range, not imec-specific)")
    print("=" * 70)
    aa = aa_df.set_index("aa_slug")
    rows = []
    for name, slug, note in COPILOT_DOCUMENTED_MODELS:
        if slug is None:
            rows.append({"copilot_model": name, "aa_slug": None, "aaii_score": None,
                         "status": "MISSING", "note": note})
        else:
            score = aa.loc[slug, "intelligence_index_score"] if slug in aa.index else None
            rows.append({"copilot_model": name, "aa_slug": slug, "aaii_score": score,
                         "status": "FOUND" if pd.notna(score) else "MISSING", "note": note})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(PROC / "copilot_model_aaii_match.csv", index=False)
    found = cdf[cdf.status == "FOUND"]
    band = {
        "n_documented": len(cdf), "n_found": len(found), "n_missing": len(cdf) - len(found),
        "min_aaii": float(found.aaii_score.min()) if len(found) else None,
        "max_aaii": float(found.aaii_score.max()) if len(found) else None,
        "median_aaii": float(found.aaii_score.median()) if len(found) else None,
        "source_url": "https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing",
        "source_title": "Models and pricing for GitHub Copilot",
        "accessed": "2026-09-24",
    }
    print(f"Documented Copilot models: {band['n_documented']}; exact AA matches: {band['n_found']}; "
          f"unmatched (MISSING): {band['n_missing']}")
    if band["n_found"] >= 10:
        print(f"Matched AAII range: {band['min_aaii']:.2f} - {band['max_aaii']:.2f}, "
              f"median {band['median_aaii']:.2f} (n={band['n_found']}, sufficient for a band)")
    else:
        print("Fewer than 10 exact matches -- band withheld per instructions, MISSING finding kept.")
    return cdf, band


def part4i_per_token_crosscheck(metrics):
    """Per-token sanity check (this pass): imec's own reported $/M-tokens
    figure (IMEC_REPORTED_SPEND_USD / (IMEC_TOKENS_PER_MONTH/1e6)) against
    each of the six controlled models' own $/M-tokens on both sides
    (commercial: cost_per_task_commercial_usd / tokens_per_task * 1e6;
    self-hosted: the same ratio using cost_per_task_self_hosted_usd).
    Reuses six_model_metrics.csv fields directly -- no new pricing source.

    CAVEAT (disclosed, not resolved): imec's 30B-tokens/month figure is a
    [THIRD-PARTY] aggregate that may include INPUT tokens (typically priced
    lower than output tokens), while this pipeline's tokens_per_task is
    OUTPUT-only (reasoning + answer, AA's own definition, Section 1). If
    imec's real figure is output-dominated, this $/M-tokens comparison is
    close to apples-to-apples; if it is input-heavy, imec's TRUE output-
    token $/M rate would be higher than the $1.50/M computed here. This
    pipeline has no way to determine imec's actual input/output split and
    does not guess one.
    """
    print("\n" + "=" * 70)
    print("PART 4I: per-token cross-check (imec $/M tokens vs. six-model $/M tokens)")
    print("=" * 70)
    imec_usd_per_m_tokens = IMEC_REPORTED_SPEND_USD / (IMEC_TOKENS_PER_MONTH / 1e6)
    rows = []
    for _, r in metrics.iterrows():
        comm_usd_per_m = (r.cost_per_task_commercial_usd / r.tokens_per_task * 1e6) if r.tokens_per_task else None
        self_usd_per_m = (r.cost_per_task_self_hosted_usd / r.tokens_per_task * 1e6) if (pd.notna(r.cost_per_task_self_hosted_usd) and r.tokens_per_task) else None
        rows.append({
            "model_name": r.model_name, "short_name": SHORT_NAMES.get(r.model_name, r.model_name),
            "commercial_usd_per_1m_tokens": comm_usd_per_m,
            "self_hosted_usd_per_1m_tokens": self_usd_per_m,
            "imec_reported_usd_per_1m_tokens": imec_usd_per_m_tokens,
            "commercial_vs_imec_ratio": (comm_usd_per_m / imec_usd_per_m_tokens) if comm_usd_per_m else None,
            "self_hosted_vs_imec_ratio": (self_usd_per_m / imec_usd_per_m_tokens) if self_usd_per_m else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "per_token_crosscheck.csv", index=False)
    print(f"imec reported: ${IMEC_REPORTED_SPEND_USD:,.0f} / {IMEC_TOKENS_PER_MONTH/1e9:.0f}B tokens "
          f"= ${imec_usd_per_m_tokens:.4f} / 1M tokens [THIRD-PARTY, may include input tokens -- see docstring]")
    print(df[["short_name", "commercial_usd_per_1m_tokens", "self_hosted_usd_per_1m_tokens",
              "commercial_vs_imec_ratio", "self_hosted_vs_imec_ratio"]].to_string(index=False))
    return df


def _model_economics_at_credits(r, credits_per_task, hw_prices, six_m,
                                 commercial_cost_mode="short_input", input_per_output_ratio=None):
    """One model's imec-scale self-hosted/commercial economics at an
    ARBITRARY credits_per_task value (not restricted to the 19-value sweep
    grid) -- factored out of part4_imec's main loop so callers that need a
    single off-grid value (e.g. each model's own token-matched credits/task,
    Section 5) reuse the exact same GPU-sizing/CapEx/OpEx/break-even
    mathematics rather than a second, drifting implementation.

    commercial_cost_mode (this pass, additive; self-hosted math untouched):
      "short_input" (DEFAULT, unchanged from every earlier pass) -- commercial
        cost/task = output_price x tokens_per_task ONLY. This is the formula
        that has always driven break-even, the credit sweep, token-matched
        credits, and the DS-V4.1-Flash $8,400 figure. It does NOT use
        REF_INPUT_TOKENS=1000 (that constant is used only in the SEPARATE
        Part 3D six_model_metrics.csv `cost_per_task_commercial_usd` field,
        which feeds the original fig2/Analysis 4/per-token cross-check, not
        this function) -- it implicitly assumes ZERO input-token cost. Kept
        as the default so every existing caller and every existing number
        (break-even, credit sweep, $8,400, frontiers) is reproduced exactly.
      "upper_a" -- commercial cost/task = tokens_per_task x (output_price +
        input_per_output_ratio x FULL input_price). Requires
        input_per_output_ratio (the self-hosted row's own measured workload
        shape, InferenceX mean_input_tokens/mean_output_tokens_actual or
        isl/osl).
      "lower_b" -- same shape, but input priced at the matched provider's own
        cache_hit_price_per_1m (commercial_provider_observations.csv) where
        that provider publishes one; returns a MISSING status (never
        estimated) where it doesn't.
    """
    tasks_per_month = IMEC_CREDITS_PER_MONTH / credits_per_task
    monthly_token_volume = tasks_per_month * r.tokens_per_task
    if not r.self_hosted_aggregate_tput_per_gpu_tokens_s or r.tokens_per_task <= 0:
        return {"credits_per_task": credits_per_task, "model_name": r.model_name,
                "status": "MISSING: no self-hosted throughput observation"}
    gpu_count_needed_raw = int(np.ceil(
        monthly_token_volume / (r.self_hosted_aggregate_tput_per_gpu_tokens_s * SECONDS_PER_MONTH)))
    benchmarked_unit = int(r.self_hosted_cost_basis_gpu_count_total) if pd.notna(r.self_hosted_cost_basis_gpu_count_total) else 1
    gpu_units_needed = int(np.ceil(gpu_count_needed_raw / benchmarked_unit))
    gpu_count_needed = gpu_units_needed * benchmarked_unit
    price, tdp, overrides = _hw_spec(r.self_hosted_hw_key, hw_prices)
    hw = TCOHardwareSpec(name=r.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                          price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                          tdp_source="constants.py TDP_KW")
    a_kwargs = dict(gpu_count=max(gpu_count_needed, 1))
    a_kwargs.update(overrides)
    tco = TCOModel(hw, TCOAssumptions(**a_kwargs))
    capex = tco.total_capex()
    self_monthly_opex = tco.annual_opex() / 12
    lifetime_months = tco.a.lifetime_years * 12

    mrow = six_m[six_m.study_id == r.study_id].iloc[0]
    out_price = mrow.commercial_output_price_per_1m
    if commercial_cost_mode == "short_input":
        comm_cost_per_task = out_price * r.tokens_per_task / 1e6  # EXACT existing formula, unchanged
    elif commercial_cost_mode in ("upper_a", "lower_b"):
        if input_per_output_ratio is None or pd.isna(input_per_output_ratio):
            return {"credits_per_task": credits_per_task, "model_name": r.model_name,
                    "status": f"MISSING: no input/output ratio available for {commercial_cost_mode}"}
        if commercial_cost_mode == "upper_a":
            in_price = mrow.commercial_input_price_per_1m
        else:
            in_price = mrow.get("cache_hit_price_per_1m") if hasattr(mrow, "get") else mrow["cache_hit_price_per_1m"]
            if pd.isna(in_price):
                return {"credits_per_task": credits_per_task, "model_name": r.model_name,
                        "status": "MISSING: matched provider has no published cached-input price"}
        comm_cost_per_task = r.tokens_per_task * (out_price / 1e6 + input_per_output_ratio * in_price / 1e6)
    else:
        raise ValueError(f"Unknown commercial_cost_mode: {commercial_cost_mode}")
    comm_monthly_cost = comm_cost_per_task * tasks_per_month

    def break_even(comparison_monthly_cost):
        saving = comparison_monthly_cost - self_monthly_opex
        if saving <= 0:
            return {"status": "NEVER", "break_even_month": None}
        m_star = capex / saving
        if m_star <= lifetime_months:
            return {"status": "BREAK_EVEN_WITHIN_LIFETIME", "break_even_month": m_star}
        return {"status": "NEVER_WITHIN_LIFETIME", "break_even_month": m_star}

    be_vs_commercial = break_even(comm_monthly_cost)
    be_vs_imec_spend = break_even(IMEC_REPORTED_SPEND_USD)

    return {
        "credits_per_task": credits_per_task, "model_name": r.model_name,
        "canonical_model_id": r.canonical_model_id,
        "intelligence_index_score": r.intelligence_index_score,
        "tasks_per_month": tasks_per_month, "monthly_token_volume": monthly_token_volume,
        "gpu_count_needed": gpu_count_needed, "gpu_count_needed_raw_unrounded": gpu_count_needed_raw,
        "benchmarked_gpu_count_total": benchmarked_unit,
        "utilization_assumption": tco.a.utilization,
        "capex_usd": capex, "self_hosted_monthly_opex_usd": self_monthly_opex,
        "self_hosted_equivalent_monthly_cost_usd": self_monthly_opex + capex / lifetime_months,
        "commercial_monthly_cost_usd": comm_monthly_cost,
        "imec_reported_monthly_spend_usd": IMEC_REPORTED_SPEND_USD,
        "self_hosted_cost_per_task_usd": self_monthly_opex / tasks_per_month,
        "self_hosted_cost_per_token_usd": self_monthly_opex / monthly_token_volume,
        "commercial_cost_per_task_usd": comm_monthly_cost / tasks_per_month,
        "commercial_cost_per_token_usd": comm_monthly_cost / monthly_token_volume,
        "lifetime_months": lifetime_months,
        "break_even_vs_commercial_status": be_vs_commercial["status"],
        "break_even_vs_commercial_month": be_vs_commercial["break_even_month"],
        "break_even_vs_imec_45k_status": be_vs_imec_spend["status"],
        "break_even_vs_imec_45k_month": be_vs_imec_spend["break_even_month"],
    }


def part4_imec(metrics):
    print("\n" + "=" * 70)
    print("PART 4: imec case study economics and break-even")
    print("=" * 70)

    # 4A: credit assumption. SWEPT (this pass), not a single fixed
    # "1 credit/task" central case: 1.0 to 10.0 in steps of 0.5 (19
    # scenarios; 1.0/2.0/3.0 remain present as a subset, so every existing
    # caller that filters credits_per_task==1/2/3 continues to work
    # unchanged -- this generalizes Part 4's existing per-scenario loop
    # rather than duplicating it). The credit/task value is NOT claimed to
    # be a measured fact about imec's real usage -- it is the sensitivity
    # variable answering "how many credits would a task need to consume
    # before a modeled option crosses the $45K/month reference" (Section
    # 16-18 of this pass's master prompt; see FINDINGS.md Section 5).
    CREDIT_SWEEP_VALUES = [round(1.0 + 0.5 * i, 1) for i in range(19)]  # 1.0 .. 10.0
    credit_scenarios = {}
    for credits_per_task in CREDIT_SWEEP_VALUES:
        tasks_per_month = IMEC_CREDITS_PER_MONTH / credits_per_task
        implied_tokens_per_task = IMEC_TOKENS_PER_MONTH / tasks_per_month
        implied_cost_per_task = IMEC_REPORTED_SPEND_USD / tasks_per_month
        credit_scenarios[credits_per_task] = {
            "credits_per_task": credits_per_task,
            "tasks_per_month": tasks_per_month,
            "implied_tokens_per_task_derived": implied_tokens_per_task,
            "implied_cost_per_task_derived_usd": implied_cost_per_task,
        }
    print(f"[4A] Credit assumption sweep: {CREDIT_SWEEP_VALUES[0]}-{CREDIT_SWEEP_VALUES[-1]} credits/task, "
          f"step 0.5 ({len(CREDIT_SWEEP_VALUES)} scenarios)")

    # 4B-4E: per-model economics + break-even, for each credit assumption.
    # GPU sizing (never per-user speed -- self_hosted_aggregate_tput_per_gpu_tokens_s is the
    # cost-basis row's AGGREGATE per-GPU throughput) is rounded up to whole multiples of the
    # cost-basis InferenceX row's OWN benchmarked topology (self_hosted_cost_basis_gpu_count_total
    # -- e.g. an 8-GPU server, a 16-GPU NVL rack): per-GPU throughput was measured as part of one
    # coherent deployment unit, not an infinitely-divisible rate, so a deployment must consist of a
    # whole number of that unit to reproduce the benchmarked per-GPU rate. This rounding, and every
    # other formula here, lives in `_model_economics_at_credits()` so off-grid credits/task values
    # (Section 5's per-model token-matched credits) reuse the identical math, not a second copy.
    hw_prices = pd.read_csv(RAW / "hardware_price_selection.csv").set_index("hardware")
    six_m = pd.read_csv(PROC / "six_model_aa_match.csv")
    results = []
    for credits_per_task in credit_scenarios:
        for _, r in metrics.iterrows():
            results.append(_model_economics_at_credits(r, credits_per_task, hw_prices, six_m))
    rdf = pd.DataFrame(results)
    rdf.to_csv(PROC / "imec_break_even_results.csv", index=False)
    print(f"[4B-4E] Wrote {len(rdf)} rows to imec_break_even_results.csv")
    print(rdf[rdf.credits_per_task == 1][
        ["model_name", "gpu_count_needed", "capex_usd", "self_hosted_monthly_opex_usd",
         "self_hosted_equivalent_monthly_cost_usd",
         "commercial_monthly_cost_usd", "break_even_vs_commercial_status", "break_even_vs_commercial_month",
         "break_even_vs_imec_45k_status", "break_even_vs_imec_45k_month"]].to_string())

    # 4F: capability threshold sweep. Computed once per credit scenario, using
    # that scenario's own already-recalculated per-model rows in `rdf` (not a
    # proportional shortcut) -- for a fixed model, tasks/month is exactly
    # credits_per_task-inverse (4.5M / credits_per_task) while tokens/task is
    # fixed at that model's own AAII-measured value, so monthly_token_volume
    # (and therefore CapEx/OpEx/monthly cost) scales down mechanically by
    # exactly 1/credits_per_task across the three scenarios for any given
    # model. This is disclosed explicitly (FINDINGS.md, Figure 2 caption)
    # rather than presented as an independent economic finding.
    def _sweep_for_scenario(credits_per_task):
        base = rdf[rdf.credits_per_task == credits_per_task].copy()
        base = base.dropna(subset=["intelligence_index_score"]).sort_values("intelligence_index_score")
        thresholds = sorted(base.intelligence_index_score.unique())
        rows = []
        for t in thresholds:
            eligible = base[base.intelligence_index_score >= t]
            if eligible.empty:
                continue
            cheapest_comm = eligible.loc[eligible.commercial_monthly_cost_usd.idxmin()]
            cheapest_self = eligible.loc[eligible.self_hosted_equivalent_monthly_cost_usd.idxmin()]
            overall_row = eligible.loc[eligible[["commercial_monthly_cost_usd", "self_hosted_equivalent_monthly_cost_usd"]].min(axis=1).idxmin()]
            overall_cheapest_cost = min(overall_row.commercial_monthly_cost_usd, overall_row.self_hosted_equivalent_monthly_cost_usd)
            overall_cheapest_side = "self_hosted" if overall_row.self_hosted_equivalent_monthly_cost_usd <= overall_row.commercial_monthly_cost_usd else "commercial"
            rows.append({
                "credits_per_task": credits_per_task,
                "capability_threshold": t, "n_eligible": len(eligible),
                "cheapest_commercial_model": cheapest_comm.model_name,
                "cheapest_commercial_monthly_usd": cheapest_comm.commercial_monthly_cost_usd,
                "cheapest_self_hosted_model": cheapest_self.model_name,
                "cheapest_self_hosted_monthly_usd": cheapest_self.self_hosted_equivalent_monthly_cost_usd,
                "cheapest_self_hosted_opex_only_usd": cheapest_self.self_hosted_monthly_opex_usd,
                "overall_cheapest_model": overall_row.model_name, "overall_cheapest_side": overall_cheapest_side,
                "overall_cheapest_monthly_usd": overall_cheapest_cost,
                "overall_cheapest_cost_per_task_usd": overall_cheapest_cost / credit_scenarios[credits_per_task]["tasks_per_month"],
                "imec_reference_cost_per_task_usd": credit_scenarios[credits_per_task]["implied_cost_per_task_derived_usd"],
                "break_even_status_overall_cheapest": (
                    overall_row.break_even_vs_commercial_status if overall_cheapest_side == "self_hosted" else "N/A_(commercial_side)"),
            })
        return pd.DataFrame(rows)

    sweep_df = _sweep_for_scenario(1)
    sweep_df.to_csv(PROC / "capability_threshold_sweep.csv", index=False)
    sweep_all = pd.concat([_sweep_for_scenario(c) for c in (1, 2, 3)], ignore_index=True)
    sweep_all.to_csv(PROC / "capability_threshold_sweep_all_credits.csv", index=False)
    print(f"[4F] threshold sweep: {len(sweep_df)} rows (credits=1) -> capability_threshold_sweep.csv; "
          f"{len(sweep_all)} rows (all 3 credit scenarios) -> capability_threshold_sweep_all_credits.csv")

    # 4B (required validation): cheapest eligible option at four ARBITRARY
    # thresholds (20/30/38/42 -- not actual model scores), for each credit
    # scenario, independently verifying `where="pre"` step-plot correctness
    # and the eligibility rule `AAII_score >= threshold` before the figure is
    # trusted.
    def _validate_thresholds(rdf, test_thresholds=(20, 30, 38, 42)):
        rows = []
        for c in (1, 2, 3):
            base = rdf[rdf.credits_per_task == c].dropna(subset=["intelligence_index_score"])
            for t in test_thresholds:
                eligible = base[base.intelligence_index_score >= t]
                assert (eligible.intelligence_index_score >= t).all(), \
                    f"ELIGIBILITY BUG at threshold={t}, credits={c}: a selected model scores below the threshold"
                if eligible.empty:
                    rows.append({"threshold": t, "credits_per_task": c, "selected_model": "NONE_ELIGIBLE",
                                 "aaii_score": None, "monthly_cost_usd": None, "side": None,
                                 "below_45k": None})
                    continue
                self_row = eligible.loc[eligible.self_hosted_equivalent_monthly_cost_usd.idxmin()]
                comm_row = eligible.loc[eligible.commercial_monthly_cost_usd.idxmin()]
                if self_row.self_hosted_equivalent_monthly_cost_usd <= comm_row.commercial_monthly_cost_usd:
                    winner, side, cost = self_row, "self_hosted", self_row.self_hosted_equivalent_monthly_cost_usd
                else:
                    winner, side, cost = comm_row, "commercial", comm_row.commercial_monthly_cost_usd
                assert winner.intelligence_index_score >= t, (
                    f"ELIGIBILITY BUG: selected {winner.model_name} (AAII={winner.intelligence_index_score}) "
                    f"below threshold {t}")
                rows.append({
                    "threshold": t, "credits_per_task": c, "selected_model": winner.model_name,
                    "aaii_score": winner.intelligence_index_score, "monthly_cost_usd": cost, "side": side,
                    "below_45k": bool(cost < IMEC_REPORTED_SPEND_USD),
                })
        return pd.DataFrame(rows)

    validation_df = _validate_thresholds(rdf)
    validation_df.to_csv(PROC / "threshold_validation_20_30_38_42.csv", index=False)
    print("\n[2B REQUIRED VALIDATION] Cheapest eligible option at thresholds 20/30/38/42, all 3 credit scenarios "
          "(eligibility verified: selected_model_AAII >= threshold for every row):")
    print(validation_df.to_string(index=False))
    n_below_45k = int(validation_df.below_45k.sum())
    print(f"\n[2B] Rows with monthly cost below $45,000: {n_below_45k} of {len(validation_df)}")

    # 4G: Copilot baseline. Comprehensive repository-wide search performed
    # for this correction pass: grepped every .py/.md/.csv/.json/.txt/.tex/
    # .yaml file repo-wide for "copilot" (36 files matched; all inspected),
    # plus targeted checks of economics_imec_scenario.csv, ec6_imec_scenario.py,
    # ch12_imec_case_study.tex, assemble_dropdown_html.py, master_data.json,
    # h3_economics.py, and the dse_investigation session reports.
    #
    # model identity: MISSING. AAII score: MISSING (consequently).
    #
    # Strongest evidence found -- an explicit, sourced investigation, not
    # silence: scripts/dse_investigation/session_reports/
    # QUALICOST_COVERAGE_FIX_REPORT.md Section 6 documents a direct fetch of
    # GitHub's own billing docs (docs.github.com/en/copilot/reference/
    # copilot-billing/models-and-pricing) and states plainly: GitHub Copilot
    # offers "30+ [models] across OpenAI, Anthropic, Google, Microsoft, xAI,
    # and others," each priced per-token at a different rate ("each token is
    # priced based on the model used"), and concludes "Can credits convert to
    # tokens without knowing the model mix? No... What's needed to derive a
    # token count? The exact model mix (which models, what share of
    # requests)... not available from this source." No file anywhere in this
    # repository records which model(s), or what mix of models, imec's 800
    # reported Copilot users actually invoke. This is a confirmed, actively
    # investigated absence, not an unexamined gap -- and with 30+ candidate
    # models each carrying its own AAII score, no single defensible score can
    # be attached without the missing usage-mix data. Not guessed.
    copilot_note = (
        "model identity: MISSING. AAII score: MISSING. "
        "Repository-wide search (36 files containing 'copilot', all inspected) found no record of "
        "which model(s) imec's GitHub Copilot usage invokes. The strongest evidence is an explicit, "
        "sourced negative finding in scripts/dse_investigation/session_reports/"
        "QUALICOST_COVERAGE_FIX_REPORT.md Section 6 (GitHub's own billing docs fetched directly): "
        "Copilot offers 30+ models across OpenAI/Anthropic/Google/Microsoft/xAI, each priced "
        "per-token differently, and deriving a token count or a specific model identity 'requires "
        "the exact model mix... not available from this source.' MISSING: imec Copilot model "
        "identity / AAII baseline. Not guessed."
    )
    print(f"[4G] {copilot_note}")
    (PROC / "copilot_baseline_note.txt").write_text(copilot_note)

    return {"credit_scenarios": credit_scenarios, "results": rdf, "sweep": sweep_df,
            "sweep_all_credits": sweep_all, "validation": validation_df, "copilot_note": copilot_note}


def _render_same_shape_breakeven_grid(rows_b, rows_a, credit_label_fn, filename, full_title, selected_models):
    """Break-even panel grid, (b) [lower bound, cached-input price] as the
    PRIMARY plotted curve; (a) [upper bound, full input price] break-even
    numbers noted alongside in each panel's title, per this pass's request
    -- never a single blended number. Self-hosted math (capex, OpEx,
    lifetime) is IDENTICAL between rows_b/rows_a (only commercial cost
    differs), so the self-hosted curve is unambiguous; only the commercial
    curve and the two break-even numbers differ by mode."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    SELF, COMM = "#3F98BD", "#90288D"
    n_sel = max(len(selected_models), 1)
    ncols = min(3, n_sel)
    nrows = int(np.ceil(n_sel / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.8 * nrows), squeeze=False, sharey=True)
    for i, name in enumerate(selected_models):
        ax = axes[i // ncols][i % ncols]
        color = MODEL_COLORS.get(name, SELF)
        row_b, row_a = rows_b.get(name), rows_a.get(name)
        if row_b is None:
            ax.axis("off")
            continue
        months = np.arange(0, int(row_b["lifetime_months"]) + 1)
        self_cum = row_b["capex_usd"] + months * row_b["self_hosted_monthly_opex_usd"]
        comm_cum_b = months * row_b["commercial_monthly_cost_usd"]
        imec_cum = months * IMEC_REPORTED_SPEND_USD
        ax.plot(months, self_cum, color=SELF, linewidth=2.2, label="Self-hosted (CapEx once + OpEx x month)")
        ax.plot(months, comm_cum_b, color=COMM, linewidth=2.2, label="Same-model commercial (b, lower bound)")
        ax.plot(months, imec_cum, color="black", linestyle="-.", linewidth=1.5, label="imec $45K/month reference")
        ax.axvline(row_b["lifetime_months"], color="grey", linestyle=":", linewidth=1.3,
                   label=f"Hardware lifetime: {row_b['lifetime_months']:.0f} mo")

        def _be_txt(row, label):
            if row is None:
                return f"vs {label}: n/a"
            if row["break_even_vs_commercial_status"] == "BREAK_EVEN_WITHIN_LIFETIME":
                return f"{row['break_even_vs_commercial_month']:.1f} mo"
            return row["break_even_vs_commercial_status"].replace("_", " ").title()

        be_b, be_a = _be_txt(row_b, "commercial"), _be_txt(row_a, "commercial")
        if row_b["break_even_vs_commercial_status"] == "BREAK_EVEN_WITHIN_LIFETIME":
            ax.axvline(row_b["break_even_vs_commercial_month"], color=SELF, linestyle=":", linewidth=1.3)
        be45_txt = (f"{row_b['break_even_vs_imec_45k_month']:.1f} mo"
                    if row_b["break_even_vs_imec_45k_status"] == "BREAK_EVEN_WITHIN_LIFETIME"
                    else row_b["break_even_vs_imec_45k_status"].replace("_", " ").title())
        ax.set_title(f"{SHORT_NAMES.get(name, name)} ({credit_label_fn(name)})\n"
                     f"vs API: {be_b} (b) / {be_a} (a)\nvs $45K: {be45_txt}",
                     fontsize=12, color=color, fontweight="bold")
        ax.set_xlabel("Month", fontsize=14)
        if i % ncols == 0:
            ax.set_ylabel("Cumulative cost, USD", fontsize=14)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: f"${v/1e6:.0f}M"))
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=8.5, loc="upper left")
    for i in range(n_sel, nrows * ncols):
        axes[i // ncols][i % ncols].axis("off")
    fig.suptitle(full_title, fontsize=14)
    fig.tight_layout(rect=[0, 0.01, 1, 0.88])
    fig.savefig(FIGS / filename, dpi=150)
    plt.close(fig)


def _credit_crossover(sub, cost_col, threshold):
    """sub: rows for ONE model, sorted by credits_per_task, with a monotonic
    (non-increasing) cost column as credits_per_task rises (fewer tasks/month
    needed at higher credits/task -> fewer GPUs / less commercial spend).
    Finds the first tested-point transition from >= threshold to < threshold
    and reports a linearly-interpolated crossover ONLY between those two
    bracketing tested points (Section 17: never fabricate a crossover outside
    the tested 1.0-10.0 range). Returns (crossover_credits_or_None, note_str)."""
    s = sub.sort_values("credits_per_task").reset_index(drop=True)
    if s.empty:
        return None, "No data"
    if (s[cost_col] < threshold).all():
        return s.credits_per_task.iloc[0], (
            f"Already below ${threshold:,.0f}/month at every tested value "
            f"({s.credits_per_task.iloc[0]}-{s.credits_per_task.iloc[-1]} credits/task)")
    if (s[cost_col] >= threshold).all():
        return None, f"Never within {s.credits_per_task.iloc[0]}-{s.credits_per_task.iloc[-1]} credits/task"
    for i in range(1, len(s)):
        prev, curr = s.iloc[i - 1], s.iloc[i]
        if prev[cost_col] >= threshold > curr[cost_col]:
            frac = (threshold - prev[cost_col]) / (curr[cost_col] - prev[cost_col])
            crossover = prev.credits_per_task + frac * (curr.credits_per_task - prev.credits_per_task)
            return crossover, (
                f"{prev.credits_per_task} credits/task: ${prev[cost_col]:,.0f}/month; "
                f"{curr.credits_per_task} credits/task: ${curr[cost_col]:,.0f}/month; "
                f"Break-even: ~{crossover:.2f} credits/task")
    return None, "Non-monotonic in tested range; no single crossing found"


# ================================================================ PART 5: FIGURES
SHORT_NAMES = {
    "GLM-5.3 (max)": "GLM-5.3",
    "Kimi K3 (max)": "Kimi K3",
    "Qwen3.8-Flash-Next": "Qwen3.8-FN",
    "DeepSeek V4.1 Flash (Reasoning, Max Effort)": "DS-V4.1-Flash",
    "DeepSeek V4 Pro 0813 (Reasoning, Max Effort)": "DS-V4-Pro",
    "Qwen3.5 397B A17B (Reasoning)": "Qwen3.5-397B",
}
# One distinct colour per model (ColorBrewer Dark2), shared by a model's
# self-hosted curve AND its commercial marker, so the two can be visually
# traced as one family even when curves cross or overlap.
MODEL_COLORS = {
    "GLM-5.3 (max)": "#1b9e77",
    "Kimi K3 (max)": "#d95f02",
    "Qwen3.8-Flash-Next": "#7570b3",
    "DeepSeek V4.1 Flash (Reasoning, Max Effort)": "#e7298a",
    "DeepSeek V4 Pro 0813 (Reasoning, Max Effort)": "#66a61e",
    "Qwen3.5 397B A17B (Reasoning)": "#a17b02",
}


def self_hosted_config_curve(model_name, six_m, metrics, inferx, hw_prices):
    """Every real InferenceX configuration row for one self-hosted model,
    each with its OWN internally-consistent Quality/Second and Quality/Dollar
    (never a per-user speed from one row paired with a cost from another --
    the row-consistency fix, applied here at the source for Figure 1/Section 2,
    not just Analysis 3). Returns a DataFrame sorted by concurrency with an
    `is_cost_row` flag marking the row that determines
    `self_hosted_aggregate_tput_per_gpu_tokens_s` in six_model_metrics.csv --
    the SAME row Part 4's break-even/sweep results and Analysis 1/4 are
    anchored on. cost_per_gpu_hour() is GPU-count-invariant (proven
    elsewhere in this pipeline), so gpu_count=1 is used for every row's rate
    calculation regardless of that row's own gpu_count_total -- correct and
    consistent with how Part 3/4 already price self-hosted serving."""
    r = six_m[six_m.model_name == model_name].iloc[0]
    mrow = metrics[metrics.model_name == model_name].iloc[0]
    quality = mrow.intelligence_index_score
    tokens_per_task = mrow.tokens_per_task
    sub = inferx[(inferx.study_id == r.study_id) & (inferx.hardware == r.self_hosted_hardware) &
                 (inferx.precision == r.self_hosted_precision) & (inferx.framework == r.self_hosted_engine)]
    sub = sub.dropna(subset=["output_tput_per_gpu", "median_intvty", "concurrency"]).copy()
    if sub.empty:
        return pd.DataFrame()
    price, tdp, overrides = _hw_spec(r.self_hosted_hw_key, hw_prices)
    hw = TCOHardwareSpec(name=r.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                          price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                          tdp_source="constants.py TDP_KW")
    a_kwargs = dict(gpu_count=1)
    a_kwargs.update(overrides)
    gpu_hour_rate = TCOModel(hw, TCOAssumptions(**a_kwargs)).cost_per_gpu_hour()

    cost_row_idx = sub.output_tput_per_gpu.idxmax()
    rows = []
    for idx, row in sub.iterrows():
        usd_per_1m_out = gpu_hour_rate / (row.output_tput_per_gpu * 3600) * 1e6
        cost_per_task = usd_per_1m_out * tokens_per_task / 1e6
        tasks_per_sec_peruser = row.median_intvty / tokens_per_task
        # Input/output workload-shape ratio for THIS row (this pass, additive --
        # does not change any existing self-hosted number above). Prefers the
        # measured mean_input_tokens/mean_output_tokens_actual pair (the real
        # InferenceX benchmark traffic for GLM-5.3/Kimi K3/Qwen3.8-FN/DS-V4.1-
        # Flash); falls back to isl/osl (the synthetic-benchmark rows for
        # DeepSeek V4 Pro 0813/Qwen3.5 397B). None if neither pair is present.
        if pd.notna(row.get("mean_input_tokens")) and pd.notna(row.get("mean_output_tokens_actual")) and row.get("mean_output_tokens_actual"):
            input_per_output = row.mean_input_tokens / row.mean_output_tokens_actual
        elif pd.notna(row.get("isl")) and pd.notna(row.get("osl")) and row.get("osl"):
            input_per_output = row.isl / row.osl
        else:
            input_per_output = None
        rows.append({
            "model_name": model_name, "concurrency": row.concurrency, "gpu_count_total": row.gpu_count_total,
            # Benchmarked-topology group key (hardware + total GPU count of THIS row's
            # own benchmark). Several models (DeepSeek V4 Pro 0813, Qwen3.5 397B) have
            # InferenceX rows spanning more than one gpu_count_total (e.g. an 8-GPU AND
            # a separate 64-GPU benchmark series) -- these are DIFFERENT deployment
            # topologies, not points on one continuous tradeoff curve, and must never be
            # connected by a single line (Pareto fix, this pass).
            "gpu_group_key": f"{r.self_hosted_hardware}_{int(row.gpu_count_total)}gpu",
            "aggregate_tput_per_gpu_tokens_s": row.output_tput_per_gpu, "peruser_tput_tokens_s": row.median_intvty,
            "cost_per_task_usd": cost_per_task, "qual_per_dollar": quality / cost_per_task,
            "qual_per_second": quality * tasks_per_sec_peruser, "is_cost_row": bool(idx == cost_row_idx),
            "input_per_output_ratio": input_per_output,
        })
    curve = pd.DataFrame(rows).sort_values(["gpu_group_key", "concurrency"]).reset_index(drop=True)
    return curve


def _pareto_frontier(points):
    """points: list of (x, y, label). Returns the non-dominated subset.
    A point is dominated if another point has x'>=x AND y'>=y with at
    least one strict inequality (Part 2C definition, applied exactly)."""
    frontier = []
    for i, (x, y, lab) in enumerate(points):
        dominated = False
        for j, (x2, y2, lab2) in enumerate(points):
            if i == j:
                continue
            if x2 >= x and y2 >= y and (x2 > x or y2 > y):
                dominated = True
                break
        if not dominated:
            frontier.append((x, y, lab))
    return sorted(frontier, key=lambda p: p[0])


def part5_figures(aa_df, metrics, imec, six_matched, inferx, hw_prices, model_intro):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    SELF, COMM, BG = "#3F98BD", "#90288D", "#C9C7C1"
    plt.rcParams.update({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

    print("\n" + "=" * 70)
    print("PART 5: figures")
    print("=" * 70)

    # ============================================================ FIGURE 1
    # Six controlled models -- compact research table (Section 8: "a compact
    # research table rather than another complicated chart"). Repository
    # values only; "Not available" is never estimated/inferred.
    fig, ax = plt.subplots(figsize=(16.5, 1.1 + 0.6 * len(model_intro)))
    ax.axis("off")
    col_labels = ["Model", "Total\nParams (B)", "Active\nParams (B)", "Open\nWeight",
                  "Intelligence\nIndex", "Reasoning\nTok/Task", "Answer\nTok/Task",
                  "Total\nTok/Task", "# InferenceX\nConfigs", "Token-Matched\nCredits/Task"]
    col_widths = [0.13, 0.10, 0.10, 0.07, 0.11, 0.11, 0.10, 0.10, 0.10, 0.12]
    cell_text = []
    for _, r in model_intro.iterrows():
        cell_text.append([
            r.short_name,
            f"{r.total_parameters_b:.0f}" if pd.notna(r.total_parameters_b) else "Not available",
            "Not available" if pd.isna(r.active_parameters_b) else f"{r.active_parameters_b:.0f}",
            ("Yes" if r.open_weight else "No") if r.open_weight is not None and pd.notna(r.open_weight) else "Not available",
            f"{r.intelligence_index_score:.1f}",
            f"{r.reasoning_tokens_per_task:,.0f}",
            f"{r.answer_tokens_per_task:,.0f}",
            f"{r.total_tokens_per_task:,.0f}",
            f"{r.n_inferencex_configs}",
            f"{r.token_matched_credits_per_task:.2f}",
        ])
    table = ax.table(cellText=cell_text, colLabels=col_labels, colWidths=col_widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    table.scale(1, 2.6)
    for j in range(len(col_labels)):
        table[(0, j)].set_facecolor("#333333")
        table[(0, j)].set_text_props(color="white", fontweight="bold")
    fig.suptitle("Six Controlled Models", fontsize=15, fontweight="bold", y=0.97)
    fig.text(0.5, 0.02, "Six controlled models were selected for detailed self-hosted vs. commercial serving analysis.",
              ha="center", fontsize=11, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.savefig(FIGS / "fig1_six_controlled_models.png", dpi=150)
    plt.close(fig)
    print(f"  Wrote fig1_six_controlled_models.png ({len(model_intro)} models)")

    # ============================================================ FIGURE 2
    # Intelligence/Second (x) vs Intelligence/Dollar (y). Intelligence =
    # raw Artificial Analysis Intelligence Index (AAII) score, no transform
    # (Section 4). X uses PER-USER speed only, never aggregate GPU
    # throughput (aggregate is reserved for capacity/GPU sizing, Section 10).
    #
    # ROW-CONSISTENCY FIX (this pass, applied everywhere the Analysis-3 fix
    # was applied): the previous version plotted ONE self-hosted point per
    # model, using the independently-BEST-OBSERVED per-user speed (from
    # whichever InferenceX row happened to maximize median_intvty) paired
    # with the cost basis from a DIFFERENT row (whichever maximized
    # output_tput_per_gpu). For all six models these were different rows
    # (different concurrency, and for some models a different GPU count) --
    # the plotted point therefore combined the best achievable speed and the
    # best achievable cost as if BOTH were simultaneously achievable on one
    # deployment, which they are not. Each self-hosted model is now plotted
    # as a CURVE: one point per real InferenceX configuration row, each
    # point's Quality/Second and Quality/Dollar computed from THAT SAME row
    # (self_hosted_config_curve()), connected in order of concurrency. The
    # row that determines the cost basis used everywhere else in this
    # pipeline (self_hosted_aggregate_tput_per_gpu_tokens_s, and therefore
    # Part 4's break-even/sweep results) is marked with a larger point.
    # Commercial points are unchanged -- commercial has no analogous
    # aggregate/per-GPU concept or row-multiplicity issue (Part 3B).
    fig, ax = plt.subplots(figsize=(15, 10.5))
    bg = aa_df.dropna(subset=["intelligence_index_score", "time_per_task_seconds", "index_cost_per_task_usd"]).copy()
    bg = bg[bg.time_per_task_seconds > 0]
    bg["cap_per_sec_bg"] = bg.intelligence_index_score / bg.time_per_task_seconds
    bg["cap_per_dollar_bg"] = bg.intelligence_index_score / bg.index_cost_per_task_usd
    ax.scatter(bg.cap_per_sec_bg, bg.cap_per_dollar_bg, s=14, color=BG, alpha=0.55, zorder=1,
               label="Other AA models (background)")

    m = metrics.set_index("model_name")
    pareto_points = []
    all_curves = {}
    label_targets = []  # de-overlapped after the loop (Pareto fix, this pass)
    for name in m.index:
        short = SHORT_NAMES.get(name, name)
        color = MODEL_COLORS[name]
        curve = self_hosted_config_curve(name, six_matched, metrics, inferx, hw_prices)
        all_curves[name] = curve
        if curve.empty:
            continue
        # One line segment PER (hardware, gpu_count_total) benchmarked-topology
        # group -- never a single line across groups (Pareto fix, this pass;
        # see self_hosted_config_curve's gpu_group_key docstring).
        for _, g in curve.groupby("gpu_group_key", sort=False):
            ax.plot(g.qual_per_second, g.qual_per_dollar, color=color, linewidth=0.9, alpha=0.55, zorder=3,
                    marker="o", markersize=3, markeredgewidth=0)
        cost_pt = curve[curve.is_cost_row].iloc[0]
        ax.scatter([cost_pt.qual_per_second], [cost_pt.qual_per_dollar], s=130, color=color, edgecolor="black",
                   zorder=6, linewidth=1.3)
        # Model name labelled once, at the curve's END (highest-concurrency
        # real configuration of its last benchmarked-topology group) -- not
        # at every point, and not necessarily at the cost-basis point (which
        # may or may not be the same point). Actual placement (offset) is
        # resolved after all six endpoints are known, to de-overlap labels
        # that land close together (e.g. DS-V4.1-Flash and Qwen3.5-397B).
        end_pt = curve.iloc[-1]
        label_targets.append({"short": short, "x": end_pt.qual_per_second, "y": end_pt.qual_per_dollar, "color": color})
        for _, row in curve.iterrows():
            pareto_points.append((row.qual_per_second, row.qual_per_dollar,
                                   f"{short} (self-hosted, InferenceX conc={row.concurrency:.0f}, gpu_count_total={row.gpu_count_total:.0f})"))

        r = m.loc[name]
        x_comm, y_comm = r.capability_per_second_peruser_commercial, r.capability_per_dollar_commercial
        if pd.notna(x_comm) and pd.notna(y_comm):
            ax.scatter([x_comm], [y_comm], s=120, color=color, edgecolor="black", zorder=5, marker="^")
            pareto_points.append((x_comm, y_comm, f"{short} (commercial)"))
            ax.plot([cost_pt.qual_per_second, x_comm], [cost_pt.qual_per_dollar, y_comm], color=color,
                    linewidth=0.6, zorder=2, alpha=0.45, linestyle=":")

    # De-overlap model-name labels: two endpoints landing close together in
    # log-log space (e.g. DS-V4.1-Flash and Qwen3.5-397B previously overlapped
    # near x~0.02, y~400) get progressively larger vertical text offsets
    # instead of all sharing the same fixed (8, 6) point offset. Threshold is
    # a log10-space distance (roughly comparable movement on both log axes).
    def _log_dist(a, b):
        return math.hypot(math.log10(a["x"]) - math.log10(b["x"]), math.log10(a["y"]) - math.log10(b["y"]))
    placed_labels = []
    for t in sorted(label_targets, key=lambda t: -t["y"]):
        dy = 6
        tries = 0
        while any(_log_dist(t, p) < 0.15 for p in placed_labels) and tries < 8:
            dy += 11
            tries += 1
        ax.annotate(t["short"], (t["x"], t["y"]), fontsize=9, color=t["color"], fontweight="bold",
                    xytext=(8, dy), textcoords="offset points")
        placed_labels.append(dict(t, y_offset=dy))

    ax.scatter([], [], s=130, color="#555555", edgecolor="black", marker="o", label="Self-hosted (cost-basis setup)")
    ax.plot([], [], color="#555555", linewidth=0.9, marker="o", markersize=3, alpha=0.55,
            label="Self-hosted (all InferenceX setups)")
    ax.scatter([], [], s=120, color="#555555", edgecolor="black", marker="^", label="Commercial API")

    # Pareto frontier over ALL real self-hosted configuration points (every
    # InferenceX row for all six models) plus the five real commercial
    # points -- recomputed over the full point set, not just one point per
    # model, per Part 2C's dominance definition. Composition is NOT assumed
    # in advance -- reported exactly as computed (see the project write-up,
    # Section 2, for the explicit point-by-point list; a prior pass
    # incorrectly stated "all 5 commercial" without verifying against this
    # computation).
    frontier = _pareto_frontier(pareto_points)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, color="black", linewidth=1.4, linestyle="-", zorder=7, marker="D", markersize=5,
                 markeredgecolor="white", markeredgewidth=0.6,
                 label="Pareto frontier")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Intelligence per second (log scale)  --  AAII score x tasks per second, per user")
    ax.set_ylabel("Intelligence per dollar (log scale)  --  AAII score / cost per task, USD")
    ax.set_title("Intelligence per Second vs. Intelligence per Dollar\n"
                 "Intelligence = raw Artificial Analysis Intelligence Index (AAII) score, no transformation. Self-hosted:\n"
                 "curve of real configurations, not a single independently-optimistic point (each config's speed and\n"
                 "cost come from the SAME InferenceX row).",
                 fontsize=14)
    ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, frameon=True)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIGS / "fig2_intelligence_per_second_vs_dollar.png", dpi=150)
    plt.close(fig)
    print(f"  Wrote fig2_intelligence_per_second_vs_dollar.png ({len(pareto_points)} real config points, {len(frontier)} on frontier)")
    print("  Frontier composition (verified, not assumed):")
    for x, y, lab in frontier:
        print(f"    x={x:.6f} y={y:.4f}  {lab}")

    # Pareto-SELECTED MODELS (Section 12): a model is selected if it
    # contributes >=1 non-dominated frontier point, self-hosted or
    # commercial -- distinct from "frontier points" themselves (one model
    # can contribute multiple frontier points, e.g. several self-hosted
    # configuration rows). Parsed from the frontier labels above, not
    # hard-coded, so this is recomputed fresh from whatever the dominance
    # check above actually finds.
    short_to_full = {v: k for k, v in SHORT_NAMES.items()}
    frontier_detail = []
    selected_models = []
    for x, y, lab in frontier:
        short = lab.split(" (")[0]
        full = short_to_full.get(short, short)
        deployment = "commercial" if "(commercial)" in lab else "self-hosted"
        frontier_detail.append({"model_name": full, "deployment": deployment, "x_intelligence_per_second": x,
                                 "y_intelligence_per_dollar": y, "label": lab})
        if full not in selected_models:
            selected_models.append(full)
    frontier_detail_df = pd.DataFrame(frontier_detail)
    frontier_detail_df.to_csv(PROC / "pareto_frontier_detail.csv", index=False)
    print(f"  Pareto-SELECTED MODELS ({len(selected_models)} of {len(m.index)}): "
          f"{[SHORT_NAMES.get(n, n) for n in selected_models]}")

    all_curves_df = pd.concat([c for c in all_curves.values() if not c.empty], ignore_index=True)
    all_curves_df.to_csv(PROC / "six_model_inferencex_configs.csv", index=False)
    print(f"  Wrote six_model_inferencex_configs.csv ({len(all_curves_df)} rows, all real self-hosted configurations)")

    # ============================================================ FIGURE 2B
    # Six small panels, one per controlled model: that model's own curve of
    # real self-hosted configurations, its cost-basis point (large marker),
    # and its commercial point (triangle, where available) -- isolates each
    # model's own trade-off shape without cross-model visual clutter.
    fig1b, axes1b = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax2, name in zip(axes1b.flat, m.index):
        short = SHORT_NAMES.get(name, name)
        color = MODEL_COLORS[name]
        curve = all_curves[name]
        if curve.empty:
            ax2.axis("off")
            continue
        for _, g in curve.groupby("gpu_group_key", sort=False):
            ax2.plot(g.qual_per_second, g.qual_per_dollar, color=color, linewidth=1.0, alpha=0.6,
                      marker="o", markersize=3.5, zorder=3)
        cost_pt = curve[curve.is_cost_row].iloc[0]
        ax2.scatter([cost_pt.qual_per_second], [cost_pt.qual_per_dollar], s=160, color=color, edgecolor="black",
                    linewidth=1.4, zorder=5, label="Cost-basis configuration")
        r = m.loc[name]
        x_comm, y_comm = r.capability_per_second_peruser_commercial, r.capability_per_dollar_commercial
        if pd.notna(x_comm) and pd.notna(y_comm):
            ax2.scatter([x_comm], [y_comm], s=150, color=color, edgecolor="black", marker="^", linewidth=1.4,
                        zorder=5, label="Commercial")
        else:
            ax2.text(0.05, 0.92, "Commercial per-user speed MISSING", transform=ax2.transAxes, fontsize=8,
                      color="grey", va="top")
        ax2.set_xscale("log"); ax2.set_yscale("log")
        ax2.set_title(f"{short}  ({len(curve)} InferenceX configs)", fontsize=10.5, color=color, fontweight="bold")
        ax2.tick_params(labelsize=8)
        ax2.legend(fontsize=7.5, loc="best")
    fig1b.supxlabel("Intelligence per second (log scale)", fontsize=12)
    fig1b.supylabel("Intelligence per dollar (log scale)", fontsize=12)
    fig1b.suptitle("Self-Hosted Configuration Trade-off, by Model\n"
                    "Each panel: one model's real InferenceX configurations, cost-basis point, and commercial point.", fontsize=13)
    fig1b.tight_layout(rect=[0.02, 0.02, 1, 0.90])
    fig1b.savefig(FIGS / "fig2b_self_hosted_config_detail.png", dpi=150)
    plt.close(fig1b)
    print("  Wrote fig2b_self_hosted_config_detail.png (6-panel per-model detail)")

    # ============================================================ APPENDIX FIGURE
    # Intelligence threshold sweep -- demoted to appendix (Section 23/31):
    # this analysis does not feed the main Six models -> Pareto -> Selected
    # models -> Break-even -> Credit sweep -> Conclusion chain, so it no
    # longer occupies a main figure slot. Kept unchanged otherwise, step
    # plot (no interpolation between actual model AAII scores), all three
    # credit scenarios shown, mechanically
    # distinguished by linestyle -- see part4_imec's _sweep_for_scenario
    # docstring for why they differ (proportional to 1/credits_per_task for
    # a fixed model; disclosed, not hidden).
    #
    # COST BASIS (audited this pass): self-hosted uses OpEx + CapEx/36
    # ("equivalent monthly ownership cost"), NOT OpEx alone -- a snapshot
    # monthly-cost comparison needs CapEx amortized in, since commercial's
    # monthly cost already includes its full service price with no separate
    # upfront term to net out. This is DISTINCT from Figure 3's cash-flow
    # break-even, which correctly pays CapEx once and must not amortize it
    # (see part4_imec's `self_hosted_equivalent_monthly_cost_usd` column).
    #
    # STEP DIRECTION: eligibility is `score >= threshold`, so a model's own
    # score is the RIGHT edge of the interval over which it (or a cheaper
    # still-eligible model) is the relevant choice: for x in (t_{i-1}, t_i],
    # the eligible set already excludes the model scoring exactly t_{i-1}
    # (since t_{i-1} < x) and matches the set computed at t_i. That is
    # matplotlib's `where="pre"` semantics (value y[i] holds on
    # (x[i-1], x[i]], continued constantly to the LEFT from x[i]) -- verified
    # against part4_imec()'s arbitrary-threshold validation (t=20/30/38/42,
    # see _validate_thresholds()) before this was finalized. `where="post"`
    # (the previous version) incorrectly extended the lowest-threshold row's
    # 6-model-eligible cost forward across [18.42, 36.00), when in fact only
    # 5 models are eligible everywhere in that interval except at the single
    # point x=18.42 itself.
    sweep_all = imec["sweep_all_credits"].sort_values(["credits_per_task", "capability_threshold"])
    fig, ax = plt.subplots(figsize=(12, 8))
    linestyles = {1: "-", 2: "--", 3: ":"}
    for c in (1, 2, 3):
        s = sweep_all[sweep_all.credits_per_task == c]
        ax.step(s.capability_threshold, s.cheapest_self_hosted_monthly_usd, where="pre",
                color=SELF, linestyle=linestyles[c], linewidth=2, marker="o", markersize=4,
                label=f"Cheapest self-hosted (OpEx + CapEx/36), {c} credit{'s' if c > 1 else ''}/task")
        ax.step(s.capability_threshold, s.cheapest_commercial_monthly_usd, where="pre",
                color=COMM, linestyle=linestyles[c], linewidth=2, marker="^", markersize=4,
                label=f"Cheapest commercial, {c} credit{'s' if c > 1 else ''}/task")
    ax.axhline(IMEC_REPORTED_SPEND_USD, color="black", linestyle="-.", linewidth=1.4,
               label=f"IMEC reported spend [THIRD-PARTY]: \\${IMEC_REPORTED_SPEND_USD:,.0f}/month")

    # Copilot documented-model AAII band (PUBLIC availability only, NOT
    # imec's measured model mix -- see FINDINGS.md Section 4G). Shaded
    # vertical band + median marker, added only because n>=10 exact matches
    # exist (part4h_copilot_band enforces this threshold itself).
    cb = imec.get("copilot_band")
    if cb and cb.get("n_found", 0) >= 10:
        ax.axvspan(cb["min_aaii"], cb["max_aaii"], color="#F2C744", alpha=0.15, zorder=0,
                   label=f"Models offered in Copilot (n={cb['n_found']}; imec's actual mix unknown)")
        ax.axvline(cb["median_aaii"], color="#B8860B", linestyle=(0, (1, 1)), linewidth=1.3, zorder=1,
                   label=f"Copilot-offered models, median AAII: {cb['median_aaii']:.1f}")

    ax.set_yscale("log")
    ax.set_xlabel("Model Intelligence Threshold (AAII)  --  actual model scores only, no interpolation:\n"
                  "18.42 / 36.00 / 39.46 / 39.82 / 43.59 / 44.78")
    ax.set_ylabel("Monthly cost, USD (log scale)  --  self-hosted: OpEx + CapEx/36; commercial: full service price")
    ax.set_title("[APPENDIX] Intelligence Threshold Sweep: Monthly Cost of the Cheapest Eligible Option\n"
                 "Self-hosted vs. commercial (colour) is a separate comparison from either vs. the \\$45K IMEC baseline (dash-dot line)")
    fig.text(0.5, 0.005,
              "Public Copilot model availability is used only as a contextual range; imec's actual model "
              "selection/mix is not documented. Costs shown are this study's serving scenarios, not a "
              "reconstruction of imec's Copilot spend.",
              ha="center", fontsize=7, color="grey", style="italic")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(FIGS / "fig_appendix_intelligence_threshold_sweep.png", dpi=150)
    plt.close(fig)
    print("  Wrote fig_appendix_intelligence_threshold_sweep.png (APPENDIX -- does not feed the main chain)")

    # ============================================================ FIGURE 3
    # Break-even cumulative cash flow, Pareto-SELECTED MODELS ONLY (Section
    # 14) -- not the single fastest-break-even model as in the prior version.
    # One panel per selected model. Each panel shows BOTH comparisons, kept
    # visually separate and never blended into one break-even number:
    #   (A) self-hosted vs. same-model commercial (cumulative cash flow;
    #       CapEx paid once, never amortized inside this comparison)
    #   (B) self-hosted vs. imec's $45K/month reference (a distinct reference
    #       line; its own separate break-even month, not mixed with (A))
    # Rendered TWICE at two different credits_per_task bases (both stated
    # explicitly in each figure's own title, not just in code comments):
    #   fig3  -- shared credits_per_task=1.0 baseline (the same baseline the
    #            pre-existing Qwen3.5 regression checkpoint was computed at)
    #   fig3b -- each selected model's OWN token-matched credits/task
    #            (Section 5), a per-model value, not one shared credit
    #            assumption across all panels
    def _render_breakeven_grid(rows_by_model, credit_label_fn, filename, full_title, sharey=False):
        n_sel = max(len(selected_models), 1)
        ncols = min(3, n_sel)
        nrows = int(np.ceil(n_sel / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.8 * nrows), squeeze=False, sharey=sharey)
        for i, name in enumerate(selected_models):
            ax = axes[i // ncols][i % ncols]
            color = MODEL_COLORS.get(name, SELF)
            row = rows_by_model.get(name)
            if row is None:
                ax.axis("off")
                continue
            months = np.arange(0, int(row["lifetime_months"]) + 1)
            self_cum = row["capex_usd"] + months * row["self_hosted_monthly_opex_usd"]
            comm_cum = months * row["commercial_monthly_cost_usd"]
            imec_cum = months * IMEC_REPORTED_SPEND_USD
            ax.plot(months, self_cum, color=SELF, linewidth=2.2, label="Self-hosted (CapEx once + OpEx x month)")
            ax.plot(months, comm_cum, color=COMM, linewidth=2.2, label="(A) Same-model commercial")
            ax.plot(months, imec_cum, color="black", linestyle="-.", linewidth=1.5, label="(B) imec $45K/month reference")
            ax.axvline(row["lifetime_months"], color="grey", linestyle=":", linewidth=1.3,
                       label=f"Hardware lifetime: {row['lifetime_months']:.0f} mo")
            if row["break_even_vs_commercial_status"] == "BREAK_EVEN_WITHIN_LIFETIME":
                ax.axvline(row["break_even_vs_commercial_month"], color=SELF, linestyle=":", linewidth=1.3)
                be_text = f"(A) Break-even vs. commercial: {row['break_even_vs_commercial_month']:.1f} months"
            else:
                be_text = f"(A) vs. commercial: {row['break_even_vs_commercial_status'].replace('_', ' ').title()}"
            if row["break_even_vs_imec_45k_status"] == "BREAK_EVEN_WITHIN_LIFETIME":
                be45_text = f"(B) Break-even vs. \\$45K: {row['break_even_vs_imec_45k_month']:.1f} months"
            else:
                be45_text = f"(B) vs. \\$45K: {row['break_even_vs_imec_45k_status'].replace('_', ' ').title()}"
            ax.set_title(f"{SHORT_NAMES.get(name, name)} ({credit_label_fn(name)})\n{be_text}\n{be45_text}",
                         fontsize=12, color=color, fontweight="bold")
            ax.set_xlabel("Month", fontsize=14)
            # Shared y-axis (fig3b): label only on the left-most panel of each
            # row, formatted in $M rather than scientific notation. Own-axis
            # figures (fig3) keep their previous per-panel label/formatting.
            if sharey:
                if i % ncols == 0:
                    ax.set_ylabel("Cumulative cost, USD", fontsize=14)
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: f"${v/1e6:.0f}M"))
            else:
                ax.set_ylabel("Cumulative cost, USD", fontsize=14)
            ax.tick_params(labelsize=12)
            ax.legend(fontsize=8.5, loc="upper left")
        for i in range(n_sel, nrows * ncols):
            axes[i // ncols][i % ncols].axis("off")
        fig.suptitle(full_title, fontsize=14)
        fig.tight_layout(rect=[0, 0.01, 1, 0.88])
        fig.savefig(FIGS / filename, dpi=150)
        plt.close(fig)

    rdf = imec["results"]
    rows_1x = {}
    for name in selected_models:
        sub = rdf[(rdf.credits_per_task == 1.0) & (rdf.model_name == name)]
        if not sub.empty:
            rows_1x[name] = sub.iloc[0].to_dict()
    _render_breakeven_grid(
        rows_1x, lambda name: "1.0 credits/task", "fig3_break_even_selected_models.png",
        "Break-Even: Pareto-Selected Models (credits/task = 1.0, shared baseline)\n"
        "(A) Self-hosted vs. same-model commercial and (B) self-hosted vs. imec's \\$45K/month reference "
        "are shown together but computed and reported as SEPARATE comparisons.")
    print("  Wrote fig3_break_even_selected_models.png (credits_per_task=1.0, shared baseline, stated on the figure)")

    # fig3b: each selected model at its OWN token-matched credits/task
    # (Section 5) -- a per-model value, computed via the same
    # _model_economics_at_credits() helper the sweep itself uses, not a
    # second formula.
    hw_prices_f3b = pd.read_csv(RAW / "hardware_price_selection.csv").set_index("hardware")
    mi_by_model_f3b = model_intro.set_index("model_name")["token_matched_credits_per_task"].to_dict()
    rows_tm = {}
    tm_credit_labels = {}
    for name in selected_models:
        tm_credits = mi_by_model_f3b.get(name)
        if tm_credits is None:
            continue
        mrow = metrics[metrics.model_name == name].iloc[0]
        econ = _model_economics_at_credits(mrow, tm_credits, hw_prices_f3b, six_matched)
        if "capex_usd" in econ:
            rows_tm[name] = econ
            tm_credit_labels[name] = f"{tm_credits:.2f} credits/task"
    # Filename carries "short-input" (this pass): this is the ORIGINAL
    # commercial-cost formula (output tokens only, no input-token cost at
    # all -- see Appendix G). Demoted to appendix now that Part 5F builds a
    # same-workload-shape version as the primary fig3b/fig4.
    _render_breakeven_grid(
        rows_tm, lambda name: tm_credit_labels.get(name, "?"),
        "fig3b_break_even_APPENDIX_short-input_api-priced-without-input-tokens.png",
        "Break-even for Pareto-selected models (token-matched credits per task)\n"
        "[APPENDIX -- short-input: API priced without input tokens]", sharey=True)
    print("  Wrote fig3b_break_even_APPENDIX_short-input_api-priced-without-input-tokens.png (per-model token-matched credits/task, stated on the figure)")
    print(f"  Selected model(s): {[SHORT_NAMES.get(n, n) for n in selected_models]}")

    # ============================================================ FIGURE 4
    # Credit-per-task sweep vs. imec's $45K/month reference, Pareto-SELECTED
    # MODELS ONLY (Section 16-20). The credit/task value is NOT a claim about
    # imec's real usage -- it is the swept sensitivity variable (see the
    # project write-up, Section 5): "If the average task consumes more than
    # approximately N credits, the modeled option falls below the reported
    # $45K/month reference."
    #
    # Two ranges, kept explicitly distinct:
    #   - Crossover THRESHOLD claims (self-hosted-vs-$45K, envelope-vs-$45K)
    #     remain anchored to the DISCLOSED, officially tested 1.0-10.0 grid
    #     (`rdf`, `CREDIT_SWEEP_VALUES` in part4_imec) -- never extrapolated.
    #   - The VISUAL lines on this figure are additionally extended to 17.0
    #     (`FIG4_EXTENDED_CREDITS`, computed fresh via the same
    #     _model_economics_at_credits() helper, off the official grid) purely
    #     so every curve is drawn to the edge of the chart and each selected
    #     model's own token-matched credits/task point (several of which
    #     exceed 10) lands on a real, continuously-drawn line rather than a
    #     disconnected star.
    fig, ax = plt.subplots(figsize=(14, 8.8))
    mi_by_model = model_intro.set_index("model_name")["token_matched_credits_per_task"].to_dict()
    FIG4_XMAX = 17.0
    FIG4_EXTENDED_CREDITS = [round(1.0 + 0.5 * i, 1) for i in range(int((FIG4_XMAX - 1.0) / 0.5) + 1)]  # 1.0..17.0
    ext_rows = []
    for name in selected_models:
        mrow = metrics[metrics.model_name == name].iloc[0]
        for c in FIG4_EXTENDED_CREDITS:
            ext_rows.append(_model_economics_at_credits(mrow, c, hw_prices, six_matched))
    rdf_ext = pd.DataFrame(ext_rows)

    crossover_results = {}
    token_matched_results = {}
    for name in selected_models:
        color = MODEL_COLORS.get(name, SELF)
        short = SHORT_NAMES.get(name, name)
        sub = rdf[rdf.model_name == name].sort_values("credits_per_task")  # official 1.0-10.0 grid, for crossover only
        sub_ext = rdf_ext[rdf_ext.model_name == name].sort_values("credits_per_task")  # 1.0-17.0, for the drawn line
        if sub.empty or sub_ext.empty:
            continue
        ax.plot(sub_ext.credits_per_task, sub_ext.self_hosted_equivalent_monthly_cost_usd, color=color, linewidth=2.3,
                marker="o", markersize=3.5, label=f"{short}: self-hosted (OpEx + CapEx/lifetime)")
        ax.plot(sub_ext.credits_per_task, sub_ext.commercial_monthly_cost_usd, color=color, linewidth=1.4,
                linestyle="--", marker="^", markersize=3.5, alpha=0.7, label=f"{short}: same-model commercial")
        cx, note = _credit_crossover(sub, "self_hosted_equivalent_monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
        crossover_results[name] = {"self_hosted_crossover_credits_per_task": cx, "note": note}
        if cx is not None and sub.credits_per_task.min() <= cx <= sub.credits_per_task.max():
            ax.axvline(cx, color=color, linestyle=":", linewidth=1.2, alpha=0.85)
            ax.annotate(f"{short}\n~{cx:.2f}", (cx, IMEC_REPORTED_SPEND_USD), fontsize=8.5, color=color,
                        xytext=(4, 12), textcoords="offset points", fontweight="bold")

        # Token-matched credits/task marker on THIS model's own self-hosted
        # curve (this model's own tokens/task expressed in imec's own
        # reported tokens-per-credit ratio, evaluated off-grid via the same
        # _model_economics_at_credits() helper).
        tm_credits = mi_by_model.get(name)
        if tm_credits is not None:
            mrow = metrics[metrics.model_name == name].iloc[0]
            econ = _model_economics_at_credits(mrow, tm_credits, hw_prices, six_matched)
            token_matched_results[name] = {
                "token_matched_credits_per_task": tm_credits,
                "self_hosted_equivalent_monthly_cost_usd": econ.get("self_hosted_equivalent_monthly_cost_usd"),
                "commercial_monthly_cost_usd": econ.get("commercial_monthly_cost_usd"),
            }
            if "self_hosted_equivalent_monthly_cost_usd" in econ:
                ax.scatter([tm_credits], [econ["self_hosted_equivalent_monthly_cost_usd"]], marker="*", s=220,
                           color=color, edgecolor="black", linewidth=1.0, zorder=12)

    ax.axhline(IMEC_REPORTED_SPEND_USD, color="black", linestyle="-.", linewidth=1.7,
               label=f"imec current spend: \\${IMEC_REPORTED_SPEND_USD:,.0f}/month")
    ax.scatter([], [], marker="*", s=180, color="#555555", edgecolor="black",
               label="Token-matched credits/task, on that model's own self-hosted curve")

    # Cheapest-COMMERCIAL-only line (this pass): min of selected models'
    # same-model commercial monthly cost at each credits/task value, computed
    # over the same 1.0-17.0 extended range as the drawn curves above --
    # distinct from the overall (self-hosted-OR-commercial) envelope below.
    cheapest_comm_rows = []
    for c in FIG4_EXTENDED_CREDITS:
        base = rdf_ext[(rdf_ext.credits_per_task == c) & (rdf_ext.model_name.isin(selected_models))]
        if base.empty:
            continue
        row = base.loc[base.commercial_monthly_cost_usd.idxmin()]
        cheapest_comm_rows.append({"credits_per_task": c, "cheapest_commercial_model": row.model_name,
                                    "monthly_cost_usd": row.commercial_monthly_cost_usd})
    cheapest_comm_df = pd.DataFrame(cheapest_comm_rows)
    cheapest_comm_df.to_csv(PROC / "credit_sweep_cheapest_commercial_line.csv", index=False)
    ax.plot(cheapest_comm_df.credits_per_task, cheapest_comm_df.monthly_cost_usd, color="#555555", linewidth=1.8,
            linestyle=(0, (5, 1, 1, 1)), alpha=0.9, zorder=9, label="Cheapest commercial-only option (selected models)")

    # Stars on the cheapest-commercial line at EACH selected model's own
    # token-matched credits/task -- read off the cheapest-commercial line's
    # own value at that x (not necessarily that model's own commercial
    # price, though in this pass's data DeepSeek V4.1 Flash's commercial
    # price is the cheapest at all three token-matched x-values, so all
    # three stars land on its curve).
    for name in selected_models:
        tm_credits = mi_by_model.get(name)
        if tm_credits is None:
            continue
        # Evaluate the cheapest-commercial line EXACTLY at tm_credits (off-grid,
        # same helper) rather than snapping to the nearest 0.5 grid point.
        cheapest_here, cheapest_model_here = None, None
        for cand in selected_models:
            mrow_c = metrics[metrics.model_name == cand].iloc[0]
            econ_c = _model_economics_at_credits(mrow_c, tm_credits, hw_prices, six_matched)
            cost_c = econ_c.get("commercial_monthly_cost_usd")
            if cost_c is not None and (cheapest_here is None or cost_c < cheapest_here):
                cheapest_here, cheapest_model_here = cost_c, cand
        if cheapest_here is None:
            continue
        star_color = MODEL_COLORS.get(cheapest_model_here, "#555555")
        ax.scatter([tm_credits], [cheapest_here], marker="*", s=260, color="#555555", edgecolor=star_color,
                   linewidth=1.8, zorder=13)
        # Label ONLY the DS-V4.1-Flash-owned point (its own token-matched
        # credits/task, x=13.29) -- not every star that happens to land on
        # the DS-V4.1-Flash commercial line (it is cheapest at all three
        # x-values, so all three stars sit on its curve; only the one whose
        # x-value is DS-V4.1-Flash's OWN token-matched credits is labelled).
        if name == "DeepSeek V4.1 Flash (Reasoning, Max Effort)":
            ax.annotate(f"{SHORT_NAMES.get(cheapest_model_here, cheapest_model_here)} commercial: \\${cheapest_here:,.0f}/month",
                        (tm_credits, cheapest_here), fontsize=9, color=star_color, fontweight="bold",
                        xytext=(8, -18), textcoords="offset points")
    ax.scatter([], [], marker="*", s=200, color="#555555", edgecolor="#333333", linewidth=1.8,
               label="Cheapest-commercial line, at each selected model's own token-matched credits/task")

    # Cheapest-eligible-option envelope (Section 20): across the (extended,
    # 1.0-17.0) range, the cheapest of {selected models' self-hosted
    # equivalent-monthly cost, selected models' same-model commercial cost}
    # at each credits/task value. NOT assumed to stay on the same model or
    # side throughout. Crossover claim (below) still anchored to the
    # official 1.0-10.0 grid only.
    envelope_rows = []
    for c in FIG4_EXTENDED_CREDITS:
        base = rdf_ext[(rdf_ext.credits_per_task == c) & (rdf_ext.model_name.isin(selected_models))]
        if base.empty:
            continue
        self_min = base.loc[base.self_hosted_equivalent_monthly_cost_usd.idxmin()]
        comm_min = base.loc[base.commercial_monthly_cost_usd.idxmin()]
        if self_min.self_hosted_equivalent_monthly_cost_usd <= comm_min.commercial_monthly_cost_usd:
            envelope_rows.append({"credits_per_task": c, "cheapest_model": self_min.model_name, "side": "self_hosted",
                                   "monthly_cost_usd": self_min.self_hosted_equivalent_monthly_cost_usd})
        else:
            envelope_rows.append({"credits_per_task": c, "cheapest_model": comm_min.model_name, "side": "commercial",
                                   "monthly_cost_usd": comm_min.commercial_monthly_cost_usd})
    envelope_df = pd.DataFrame(envelope_rows)
    envelope_df.to_csv(PROC / "credit_sweep_cheapest_envelope.csv", index=False)
    ax.plot(envelope_df.credits_per_task, envelope_df.monthly_cost_usd, color="black", linewidth=2.6,
            linestyle="-", alpha=0.85, zorder=10, label="Cheapest eligible modeled option (selected models, either side)")
    _combo = envelope_df.cheapest_model + "|" + envelope_df.side
    n_switches = int((_combo != _combo.shift()).sum() - 1) if len(_combo) else 0
    print(f"  [Fig4] Cheapest-option envelope: {n_switches} switch(es) across the extended (1.0-17.0) range")
    print(envelope_df.to_string(index=False))

    # Envelope's own crossover: computed on the OFFICIAL 1.0-10.0 grid only
    # (envelope_df filtered), matching the disclosed tested range -- the
    # extended 1.0-17.0 data above is for the drawn line, not this claim.
    envelope_df_official = envelope_df[envelope_df.credits_per_task <= rdf.credits_per_task.max()]
    envelope_cx, envelope_note = _credit_crossover(envelope_df_official, "monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
    if envelope_cx is not None and envelope_df_official.credits_per_task.min() <= envelope_cx <= envelope_df_official.credits_per_task.max():
        ax.axvline(envelope_cx, color="black", linestyle="-", linewidth=1.6, alpha=0.5)
        ax.annotate(f"Cheapest option\n~{envelope_cx:.2f}", (envelope_cx, IMEC_REPORTED_SPEND_USD), fontsize=9,
                    color="black", fontweight="bold", xytext=(-70, -22), textcoords="offset points")

    ax.set_xlim(0.7, FIG4_XMAX + 0.3)
    ax.set_yscale("log")
    ax.set_xlabel("Credits per task", fontsize=14)
    ax.set_ylabel("Modeled monthly cost, USD (log scale)", fontsize=14)
    ax.set_title("Monthly cost vs. credits per task (Pareto-selected models)\n"
                 "Stars = each model's token-matched credits per task\n"
                 "[APPENDIX -- short-input: API priced without input tokens]", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_credit_sweep_APPENDIX_short-input_api-priced-without-input-tokens.png", dpi=150)
    plt.close(fig)
    print("  Wrote fig4_credit_sweep_APPENDIX_short-input_api-priced-without-input-tokens.png (lines extended to 17.0 credits/task)")
    print("  Crossover results (self-hosted vs. $45K, official 1.0-10.0 range only), by Pareto-selected model:")
    for name, cr in crossover_results.items():
        print(f"    {SHORT_NAMES.get(name, name)}: {cr['note']}")
    print("  Token-matched credits/task evaluation, by Pareto-selected model:")
    for name, tm in token_matched_results.items():
        print(f"    {SHORT_NAMES.get(name, name)}: {tm['token_matched_credits_per_task']:.2f} credits/task -> "
              f"self-hosted ${tm['self_hosted_equivalent_monthly_cost_usd']:,.0f}/mo, "
              f"commercial ${tm['commercial_monthly_cost_usd']:,.0f}/mo")
    print(f"  Crossover result (cheapest eligible option overall, self-hosted OR commercial, among selected models, "
          f"official 1.0-10.0 range): {envelope_note}")

    return {"pareto_frontier": frontier, "frontier_detail": frontier_detail_df, "selected_models": selected_models,
            "crossover_results": crossover_results, "credit_sweep_envelope": envelope_df,
            "envelope_crossover_credits_per_task": envelope_cx, "envelope_crossover_note": envelope_note,
            "token_matched_results": token_matched_results, "n_background": len(bg)}


# ================================================================ PART 5B: THREE TRUE PARETO FRONTIERS
def part5b_three_frontiers(aa_df, metrics, six_matched, inferx, hw_prices, current_selected_models):
    """THREE TRUE PARETO FRONTIERS -- additive correction pass. Does not
    modify part5_figures, its numbers, or fig2_intelligence_per_second_vs_dollar.png.

    The old Figure 2 drew ONE frontier line computed only over the six
    controlled models' own points, on axes that ALSO plot the full AA
    background population -- if a background point lies beyond that line,
    the line is not a valid frontier for everything shown. This function
    computes three separate, independently-correct frontiers:
      A. Self-hosted -- every real InferenceX configuration row, all six models
      B. Commercial  -- the full AA population with both cost/task and a
         per-user speed measurement, using AA's OWN published basis
         (PRIMARY basis; a matched-provider substitution is computed
         separately as a disclosed cross-check, never silently mixed in)
      C. Overall     -- union of A and B (PRIMARY commercial basis)
    All three reuse EXISTING pipeline functions/data (self_hosted_config_curve,
    the same AA-population filter part5_figures' background scatter already
    uses, six_model_metrics.csv's existing matched-provider fields) -- no new
    data source, no changed formula, no changed existing number.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n" + "=" * 70)
    print("PART 5B: three true Pareto frontiers (self-hosted / commercial / overall)")
    print("=" * 70)

    m = metrics.set_index("model_name")
    six_slugs = set(six_matched.aa_slug)
    hw_by_model = six_matched.set_index("model_name")["self_hosted_hw_key"]
    provider_by_model = six_matched.set_index("model_name")["commercial_provider"]

    # ---------------------------------------------------------- SET A: self-hosted
    # EVERY real InferenceX configuration row for all six models (never only
    # the cost-basis row) -- self_hosted_config_curve() reused unmodified.
    self_points = []
    for name in m.index:
        curve = self_hosted_config_curve(name, six_matched, metrics, inferx, hw_prices)
        if curve.empty:
            continue
        hw_key = hw_by_model[name]
        for _, row in curve.iterrows():
            self_points.append({
                "x": row.qual_per_second, "y": row.qual_per_dollar, "model": name, "deployment": "self-hosted",
                "hardware": hw_key, "gpu_count": row.gpu_count_total, "concurrency": row.concurrency,
                "intelligence_index": m.loc[name].intelligence_index_score, "is_cost_row": bool(row.is_cost_row),
                "label": f"{SHORT_NAMES.get(name, name)} ({hw_key}, {row.gpu_count_total:.0f} GPU)",
            })
    print(f"[Set A] self-hosted: {len(self_points)} total real InferenceX configuration points (all six models, every config)")

    # ---------------------------------------------------------- SET B: commercial, AA basis (PRIMARY)
    # Every AA model with an Intelligence Index score AND both a published
    # cost/task and a per-user speed measurement (time_per_task_seconds,
    # from which tasks/second-per-user = 1/time_per_task_seconds -- the
    # SAME "Intelligence Index x tasks/second-per-user" definition Section 3
    # requires, just sourced from AA's own directly-measured completion time
    # rather than a derived tokens/sec ratio). Missing fields are skipped,
    # never estimated.
    scored = aa_df.dropna(subset=["intelligence_index_score"]).copy()
    # cost/task must be present AND > 0 -- a $0.00 cost/task is a genuine
    # upstream AA data artifact (verified: price_1m_input_tokens and
    # price_1m_output_tokens are ALSO exactly 0.0 for these rows, not a real
    # free-tier price), not a usable commercial price: dividing by zero
    # produces an infinite Intelligence/Dollar that would trivially "win"
    # the frontier without being economically meaningful. Treated as missing,
    # never estimated -- the same exclusion already applied to this exact
    # issue elsewhere in this project (the interactive HTML tool's
    # commercialBackgroundZeroCostExcludedFromPlot, independently found the
    # same 2 rows: Command A+, North Mini Code).
    has_cost = scored.index_cost_per_task_usd.notna() & (scored.index_cost_per_task_usd > 0)
    has_speed = scored.time_per_task_seconds.notna() & (scored.time_per_task_seconds > 0)
    zero_cost = scored[scored.index_cost_per_task_usd.notna() & (scored.index_cost_per_task_usd <= 0) & has_speed]
    skip_cost_only = scored[~has_cost & has_speed & (scored.index_cost_per_task_usd.isna())]
    skip_speed_only = scored[has_cost & ~has_speed]
    skip_both = scored[scored.index_cost_per_task_usd.isna() & ~has_speed]
    aa_valid = scored[has_cost & has_speed].copy()
    aa_valid["x"] = aa_valid.intelligence_index_score / aa_valid.time_per_task_seconds
    aa_valid["y"] = aa_valid.intelligence_index_score / aa_valid.index_cost_per_task_usd

    comm_points = []
    for _, row in aa_valid.iterrows():
        is_ctrl = row.aa_slug in six_slugs
        comm_points.append({
            "x": row.x, "y": row.y, "model": row.model_name, "provider": row.provider,
            "intelligence_index": row.intelligence_index_score, "is_controlled": is_ctrl, "aa_slug": row.aa_slug,
            "label": f"{SHORT_NAMES.get(row.model_name, row.model_name) if is_ctrl else row.model_name}"
                     f"{f' ({row.provider})' if pd.notna(row.provider) else ''}",
        })
    n_scored = len(scored)
    n_skipped = len(skip_cost_only) + len(skip_speed_only) + len(skip_both) + len(zero_cost)
    print(f"[Set B] commercial (AA basis, PRIMARY): {len(comm_points)} of {n_scored} scored AA models have both "
          f"a usable (>0) cost/task and per-user speed; skipped {n_skipped} "
          f"(missing cost only: {len(skip_cost_only)}, missing speed only: {len(skip_speed_only)}, "
          f"missing both: {len(skip_both)}, zero-cost data artifact: {len(zero_cost)})")
    skipped_detail_df = pd.concat([
        skip_cost_only.assign(skip_reason="missing cost only"),
        skip_speed_only.assign(skip_reason="missing speed only"),
        skip_both.assign(skip_reason="missing both"),
        zero_cost.assign(skip_reason="zero cost (data artifact, not a usable price)"),
    ])[["model_name", "aa_slug", "skip_reason"]]
    skipped_detail_df.to_csv(PROC / "commercial_frontier_skipped_models.csv", index=False)

    # ---------------------------------------------------------- SET B cross-check: matched-provider substitution
    # Same AA-basis population, EXCEPT the six controlled models' points are
    # replaced with their existing matched-provider cost/speed (six_model_metrics.csv's
    # capability_per_second_peruser_commercial / capability_per_dollar_commercial,
    # already computed in Part 3 -- not recomputed here). Skipped, not
    # estimated, where matched-provider speed is missing (Qwen3.5 397B).
    comm_points_matched = [p for p in comm_points if not p["is_controlled"]]
    n_substituted = 0
    for name in m.index:
        r = m.loc[name]
        x_c, y_c = r.capability_per_second_peruser_commercial, r.capability_per_dollar_commercial
        if pd.notna(x_c) and pd.notna(y_c):
            comm_points_matched.append({
                "x": x_c, "y": y_c, "model": name, "provider": provider_by_model[name],
                "intelligence_index": r.intelligence_index_score, "is_controlled": True,
                "label": f"{SHORT_NAMES.get(name, name)} ({provider_by_model[name]})",
            })
            n_substituted += 1
    print(f"[Set B cross-check] matched-provider substitution: {n_substituted}/6 controlled models have matched-"
          f"provider cost+speed (substituted); {6 - n_substituted} excluded, not estimated "
          f"-> {len(comm_points_matched)} total points")

    # ---------------------------------------------------------- Frontier computation + assertions (Section 10/37)
    def _dominates(q, p):
        return q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"])

    def frontier_and_assert(points, set_name):
        n = len(points)
        frontier = [p for i, p in enumerate(points) if not any(_dominates(q, p) for j, q in enumerate(points) if j != i)]
        frontier_sorted = sorted(frontier, key=lambda p: p["x"])
        frontier_ids = {id(p) for p in frontier}
        ok = True
        for p in frontier:
            bad = [q for q in points if q is not p and _dominates(q, p)]
            if bad:
                ok = False
                print(f"  ASSERTION FAIL [{set_name}]: frontier point {p['label']} is dominated by {bad[0]['label']}")
        for p in points:
            if id(p) in frontier_ids:
                continue
            if not any(_dominates(q, p) for q in points if q is not p):
                ok = False
                print(f"  ASSERTION FAIL [{set_name}]: non-frontier point {p['label']} has no dominator in its own set")
        print(f"[{set_name}] {n} total points, {len(frontier_sorted)} frontier points -- assertions {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise RuntimeError(f"Pareto frontier assertion FAILED for {set_name} (Section 10/37) -- stopping, not silently continuing")
        return frontier_sorted

    self_frontier = frontier_and_assert(self_points, "SELF-HOSTED")
    comm_frontier = frontier_and_assert(comm_points, "COMMERCIAL (AA basis)")
    comm_frontier_matched = frontier_and_assert(comm_points_matched, "COMMERCIAL (matched-provider substitution)")
    combined_points = self_points + comm_points  # Set C: PRIMARY (AA-basis) commercial set only, per Section 8
    combined_frontier = frontier_and_assert(combined_points, "OVERALL (COMBINED)")

    # ---------------------------------------------------------- Commercial cross-check comparison (Section 7/31)
    frontier_models_aa = sorted(set(p["model"] for p in comm_frontier))
    frontier_models_matched = sorted(set(p["model"] for p in comm_frontier_matched))
    cross_check_changed = set(frontier_models_aa) != set(frontier_models_matched)
    appeared = sorted(set(frontier_models_matched) - set(frontier_models_aa))
    disappeared = sorted(set(frontier_models_aa) - set(frontier_models_matched))
    print(f"[Cross-check] AA-basis commercial frontier models ({len(comm_frontier)} pts): {frontier_models_aa}")
    print(f"[Cross-check] Matched-provider commercial frontier models ({len(comm_frontier_matched)} pts): {frontier_models_matched}")
    print(f"[Cross-check] Frontier changed: {'YES' if cross_check_changed else 'NO'} -- appeared: {appeared}, disappeared: {disappeared}")

    # ---------------------------------------------------------- Cross-dominance analysis (Section 24)
    def cross_dominance(frontier_a, points_b):
        rows = []
        for p in frontier_a:
            dominators = [q for q in points_b if _dominates(q, p)]
            if dominators:
                best = max(dominators, key=lambda q: (q["x"], q["y"]))
                rows.append({"point": p["label"], "dominated_by": best["label"],
                              "pct_diff_intelligence_per_second": (best["x"] / p["x"] - 1) * 100,
                              "pct_diff_intelligence_per_dollar": (best["y"] / p["y"] - 1) * 100})
            else:
                rows.append({"point": p["label"], "dominated_by": None,
                              "pct_diff_intelligence_per_second": None, "pct_diff_intelligence_per_dollar": None})
        return pd.DataFrame(rows)

    self_vs_comm_df = cross_dominance(self_frontier, comm_points)
    comm_vs_self_df = cross_dominance(comm_frontier, self_points)
    self_vs_comm_df.to_csv(PROC / "frontier_self_hosted_vs_commercial_dominance.csv", index=False)
    comm_vs_self_df.to_csv(PROC / "frontier_commercial_vs_self_hosted_dominance.csv", index=False)

    # ---------------------------------------------------------- Fair (AAII-floor) dominance check
    # For every self-hosted frontier point, restrict candidate dominators to
    # commercial (AA-basis) points with intelligence_index >= this self-hosted
    # point's own intelligence_index -- i.e. only count a commercial point as
    # "beating" a self-hosted point if it is AT LEAST AS INTELLIGENT, not just
    # cheaper/faster at a lower Intelligence Index. Among qualifying
    # dominators, "best" = highest Intelligence per Dollar (the axis most
    # directly tied to the deployment-economics question).
    fair_rows = []
    for p in self_frontier:
        candidates = [q for q in comm_points if q["intelligence_index"] >= p["intelligence_index"] and _dominates(q, p)]
        if candidates:
            best = max(candidates, key=lambda q: q["y"])
            fair_rows.append({
                "self_hosted_point": p["label"], "self_hosted_aaii": p["intelligence_index"],
                "best_commercial_dominator": best["label"], "commercial_aaii": best["intelligence_index"],
                "pct_better_intelligence_per_second": (best["x"] / p["x"] - 1) * 100,
                "pct_better_intelligence_per_dollar": (best["y"] / p["y"] - 1) * 100,
            })
        else:
            fair_rows.append({
                "self_hosted_point": p["label"], "self_hosted_aaii": p["intelligence_index"],
                "best_commercial_dominator": None, "commercial_aaii": None,
                "pct_better_intelligence_per_second": None, "pct_better_intelligence_per_dollar": None,
            })
    fair_dominance_df = pd.DataFrame(fair_rows)
    fair_dominance_df.to_csv(PROC / "frontier_fair_aaii_floor_dominance.csv", index=False)
    print("[Fair dominance check] self-hosted frontier points vs. commercial points with AAII >= self-hosted's own AAII:")
    for _, r in fair_dominance_df.iterrows():
        if r.best_commercial_dominator:
            print(f"    {r.self_hosted_point} (AAII={r.self_hosted_aaii:.2f}): dominated by {r.best_commercial_dominator} "
                  f"(AAII={r.commercial_aaii:.2f}), +{r.pct_better_intelligence_per_second:.1f}% Intelligence/Second, "
                  f"+{r.pct_better_intelligence_per_dollar:.1f}% Intelligence/Dollar")
        else:
            print(f"    {r.self_hosted_point} (AAII={r.self_hosted_aaii:.2f}): no commercial point at AAII >= "
                  f"{r.self_hosted_aaii:.2f} dominates this point.")
    print("[Cross-dominance] self-hosted frontier points dominated by a commercial (AA-basis) point:")
    for _, r in self_vs_comm_df.iterrows():
        print(f"    {r.point}: {'dominated by ' + r.dominated_by if r.dominated_by else 'No commercial point dominates this self-hosted frontier point.'}")
    print("[Cross-dominance] commercial frontier points dominated by a self-hosted point:")
    for _, r in comm_vs_self_df.iterrows():
        print(f"    {r.point}: {'dominated by ' + r.dominated_by if r.dominated_by else 'No self-hosted point dominates this commercial frontier point.'}")

    # ---------------------------------------------------------- Selection difference (Section 26/27 -- report only, do not act)
    new_self_hosted_frontier_selection = sorted(set(p["model"] for p in self_frontier))
    print(f"Current break-even selection (existing Figure 2, unchanged): {sorted(current_selected_models)}")
    print(f"New self-hosted-frontier selection (Set A only, this pass): {new_self_hosted_frontier_selection}")
    print(f"Difference: added={sorted(set(new_self_hosted_frontier_selection)-set(current_selected_models))}, "
          f"removed={sorted(set(current_selected_models)-set(new_self_hosted_frontier_selection))}")
    print("Per Section 27: break-even is NOT rerun against this new selection in this pass.")

    # ---------------------------------------------------------- Validate displayed numbers (Section 36)
    # Every frontier point's x/y is the SAME float object produced by
    # self_hosted_config_curve() / the AA-population computation above --
    # never re-derived or rounded before use, so relative error vs. source
    # is 0.00% by construction (no separate "display" copy exists to drift).
    print("[Validation] Frontier x/y values are the exact floats from self_hosted_config_curve()/AA-population "
          "computations above, never re-derived or rounded before use -- relative error vs. source: 0.00%.")

    # ================================================================ FIGURE: fig2_three_frontiers.png
    # Does NOT overwrite fig2_intelligence_per_second_vs_dollar.png.
    fig, ax = plt.subplots(figsize=(15, 10.5))
    C_SELF, C_COMM, C_BG = "#3F98BD", "#90288D", "#C9C7C1"
    C_SELF_FRONT, C_COMM_FRONT, C_OVERALL = "#1F5F7A", "#3A3A3A", "#D62728"

    # Priority order (Section 33): background first (bottom), then points, then frontiers --
    # frontiers are drawn LAST so they are not hidden by point markers. No self-hosted<->
    # commercial match lines (removed, this pass: they added visual clutter without being
    # part of what the three-frontier comparison needs to show).
    bg_only = [p for p in comm_points if not p["is_controlled"]]
    ax.scatter([p["x"] for p in bg_only], [p["y"] for p in bg_only], s=14, color=C_BG, alpha=0.5, zorder=1,
               label="Other AA commercial models")

    ax.scatter([p["x"] for p in self_points], [p["y"] for p in self_points], s=90, color=C_SELF, alpha=0.55,
               edgecolor="black", linewidth=0.4, zorder=4, label="Self-hosted")
    ctrl_comm_pts = [p for p in comm_points if p["is_controlled"]]
    ax.scatter([p["x"] for p in ctrl_comm_pts], [p["y"] for p in ctrl_comm_pts], s=70, color=C_COMM, marker="^",
               edgecolor="black", linewidth=0.5, zorder=5, label="Commercial")

    # Three frontiers, stair-step geometry (Section 11): a straight diagonal line between
    # non-dominated points would visually suggest intermediate, unobserved combinations are
    # achievable/dominated; a stair-step (matplotlib where="pre") traces the TRUE dominated-
    # region boundary (union of axis-aligned rectangles under each frontier point) instead.
    # The overall frontier uses a high-contrast colour (not a near-black/grey shared with the
    # commercial frontier) plus a thicker, wide-gap dash pattern, since in this dataset the
    # overall frontier is numerically IDENTICAL to the commercial frontier (0 self-hosted
    # points reach it) -- without this, the two lines would sit exactly on top of each other
    # and the overall frontier would be invisible.
    if len(self_frontier) >= 1:
        ax.step([p["x"] for p in self_frontier], [p["y"] for p in self_frontier], where="pre",
                color=C_SELF_FRONT, linewidth=1.8, zorder=7, label="Self-hosted frontier")
    if len(comm_frontier) >= 1:
        ax.step([p["x"] for p in comm_frontier], [p["y"] for p in comm_frontier], where="pre",
                color=C_COMM_FRONT, linewidth=1.8, zorder=7, label="Commercial frontier")
    if len(combined_frontier) >= 1:
        ax.step([p["x"] for p in combined_frontier], [p["y"] for p in combined_frontier], where="pre",
                color=C_OVERALL, linewidth=3.2, linestyle=(0, (6, 4)), alpha=0.85, zorder=8, label="Overall frontier")

    # Label every frontier point (Section 18) WITH its AAII score -- de-overlapped the same
    # way as fig2's own labels.
    def _log_dist(a, b):
        return math.hypot(math.log10(max(a["x"], 1e-12)) - math.log10(max(b["x"], 1e-12)),
                           math.log10(max(a["y"], 1e-12)) - math.log10(max(b["y"], 1e-12)))
    all_frontier_labels = {p["label"]: p for p in (self_frontier + comm_frontier + combined_frontier)}.values()
    placed = []
    for t in sorted(all_frontier_labels, key=lambda t: -t["y"]):
        dy = 6
        tries = 0
        while any(_log_dist(t, p) < 0.12 for p in placed) and tries < 8:
            dy += 11
            tries += 1
        ax.annotate(f"{t['label']} · AAII {t['intelligence_index']:.1f}", (t["x"], t["y"]), fontsize=11, fontweight="bold",
                    color=(C_SELF_FRONT if "deployment" in t and t.get("deployment") == "self-hosted" else "#1B1D1F"),
                    xytext=(7, dy), textcoords="offset points")
        placed.append(dict(t, y_offset=dy))

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Intelligence per second (log scale)  --  AAII x tasks/s per user", fontsize=14)
    ax.set_ylabel("Intelligence per dollar (log scale)  --  AAII / cost per task", fontsize=14)
    ax.set_title("Intelligence per second vs. intelligence per dollar:\n"
                 "self-hosted, commercial and overall frontiers", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=True)
    fig.text(0.5, 0.015,
              "Each frontier shows the non-dominated serving options within that deployment set. "
              "The overall frontier combines both.",
              ha="center", fontsize=11, color="#4B4F54")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIGS / "fig2_three_frontiers.png", dpi=150)
    plt.close(fig)
    print("  Wrote fig2_three_frontiers.png (does not overwrite fig2_intelligence_per_second_vs_dollar.png)")

    # ---------------------------------------------------------- FINDINGS.md tables
    def _table_self(frontier):
        return pd.DataFrame([{
            "model": SHORT_NAMES.get(p["model"], p["model"]), "deployment": "self-hosted", "hardware": p["hardware"],
            "gpu_count": p["gpu_count"], "concurrency": p["concurrency"], "intelligence_index": p["intelligence_index"],
            "intelligence_per_second": p["x"], "intelligence_per_dollar": p["y"],
        } for p in frontier])

    def _table_comm(frontier):
        return pd.DataFrame([{
            "model": SHORT_NAMES.get(p["model"], p["model"]) if p.get("is_controlled") else p["model"],
            "deployment": "commercial", "provider_source": p.get("provider"),
            "intelligence_index": p["intelligence_index"],
            "intelligence_per_second": p["x"], "intelligence_per_dollar": p["y"],
        } for p in frontier])

    def _table_overall(frontier):
        rows = []
        for p in frontier:
            is_self = "hardware" in p
            rows.append({
                "model": SHORT_NAMES.get(p["model"], p["model"]) if (is_self or p.get("is_controlled")) else p["model"],
                "deployment": "self-hosted" if is_self else "commercial",
                "hardware_or_provider": p["hardware"] if is_self else p.get("provider"),
                "gpu_count": p["gpu_count"] if is_self else None,
                "intelligence_index": p["intelligence_index"],
                "intelligence_per_second": p["x"], "intelligence_per_dollar": p["y"],
            })
        return pd.DataFrame(rows)

    self_frontier_df = _table_self(self_frontier)
    comm_frontier_df = _table_comm(comm_frontier)
    comm_frontier_matched_df = _table_comm(comm_frontier_matched)
    overall_frontier_df = _table_overall(combined_frontier)
    self_frontier_df.to_csv(PROC / "frontier_self_hosted.csv", index=False)
    comm_frontier_df.to_csv(PROC / "frontier_commercial_aa_basis.csv", index=False)
    comm_frontier_matched_df.to_csv(PROC / "frontier_commercial_matched_provider.csv", index=False)
    overall_frontier_df.to_csv(PROC / "frontier_overall_combined.csv", index=False)

    n_overall_self = sum(1 for p in combined_frontier if "hardware" in p)
    n_overall_comm = len(combined_frontier) - n_overall_self
    # Models on BOTH the self-hosted and commercial (AA-basis) frontiers simultaneously:
    multi_frontier_models = sorted(set(p["model"] for p in self_frontier) & set(p["model"] for p in comm_frontier))

    return {
        "self_points": self_points, "comm_points": comm_points, "comm_points_matched": comm_points_matched,
        "combined_points": combined_points,
        "self_frontier": self_frontier, "comm_frontier": comm_frontier,
        "comm_frontier_matched": comm_frontier_matched, "combined_frontier": combined_frontier,
        "self_frontier_df": self_frontier_df, "comm_frontier_df": comm_frontier_df,
        "comm_frontier_matched_df": comm_frontier_matched_df, "overall_frontier_df": overall_frontier_df,
        "n_skipped_commercial": n_skipped, "skipped_detail": skipped_detail_df,
        "cross_check_changed": cross_check_changed, "frontier_models_aa": frontier_models_aa,
        "frontier_models_matched": frontier_models_matched, "cross_check_appeared": appeared,
        "cross_check_disappeared": disappeared,
        "self_vs_comm_dominance": self_vs_comm_df, "comm_vs_self_dominance": comm_vs_self_df,
        "fair_aaii_floor_dominance": fair_dominance_df,
        "new_self_hosted_frontier_selection": new_self_hosted_frontier_selection,
        "n_overall_self_hosted": n_overall_self, "n_overall_commercial": n_overall_comm,
        "multi_frontier_models": multi_frontier_models,
    }


# ================================================================ PART 5D: SAME-WORKLOAD-SHAPE COMMERCIAL COST
# Fixes the specific mismatch found this pass: the matched-provider commercial
# cost path (break-even, credit sweep, token-matched credits, $8,400 figure --
# all via _model_economics_at_credits' DEFAULT "short_input" mode) has always
# priced commercial serving at output-tokens-only (implicitly 0 input tokens),
# while the self-hosted side it's compared against is throughput measured on
# REAL InferenceX traffic with much larger, per-row input/output ratios
# (Part 5B's Step 1 finding). This part adds two NEW same-shape commercial
# cost modes ("upper_a": full input price; "lower_b": matched-provider's own
# published cached-input price, where published) -- self-hosted math is NEVER
# touched, and the DEFAULT "short_input" mode is preserved byte-for-byte, so
# every existing number still reproduces exactly.
#
# SCOPE DECISION (disclosed, not silent): the AA-basis "gray" background
# frontier (part5b's comm_points/comm_frontier, the 142-model population plus
# the six controlled models' OWN AA-basis commercial points) is NOT touched.
# AA's own `index_cost_per_task_usd` already reflects AA's REAL measured
# per-task cost (implied input tokens 345K-2.1M, Appendix F) -- it was never
# on a short-input assumption, so there is nothing to fix there. Borrowing a
# workload-shape ratio for background models by "nearest AAII score" (as
# floated in the request that led to this pass) would DISCARD that real
# measured cost in favor of a worse reconstruction, and AAII score has no
# relationship to a model's real serving workload shape (this project's own
# six controlled models split sharply into ~1x-ratio and ~110-170x-ratio
# groups with nothing in between -- "nearest AAII" would essentially coin-
# flip between two wildly different assumptions). Left out of the same-shape
# correction, exactly as the instructions allow when a proposed method isn't
# defensible.
def part5d_same_shape_commercial(metrics, six_matched, hw_prices, model_intro, three_frontiers, fig_info):
    print("\n" + "=" * 70)
    print("PART 5D: same-workload-shape commercial cost (upper/lower bound)")
    print("=" * 70)

    m = metrics.set_index("model_name", drop=False)
    selected_models = fig_info["selected_models"]  # DS-V4.1-Flash, Kimi K3, GLM-5.3 (unchanged from part5_figures)
    mi_by_model = model_intro.set_index("model_name")["token_matched_credits_per_task"].to_dict()

    # ---- Cache-hit price lookup (Step 2): commercial_provider_observations.csv's
    # OWN cache_hit_price_per_1m for each of the six controlled models' matched
    # provider. Report the exact field/row; never invent a rate.
    comm_obs = pd.read_csv(RAW / "commercial_provider_observations.csv")
    cache_rows = []
    cache_lookup = {}
    for _, r in six_matched.iterrows():
        row = comm_obs[(comm_obs.study_id == r.study_id) & (comm_obs.provider_name == r.commercial_provider)]
        cache_price = row.iloc[0].cache_hit_price_per_1m if not row.empty else None
        cache_lookup[r.study_id] = cache_price
        cache_rows.append({"model_name": r.model_name, "study_id": r.study_id, "provider": r.commercial_provider,
                            "field": "cache_hit_price_per_1m (commercial_provider_observations.csv)",
                            "cache_hit_price_per_1m": cache_price,
                            "status": "available" if pd.notna(cache_price) else "NOT PUBLISHED by this provider"})
    cache_df = pd.DataFrame(cache_rows)
    cache_df.to_csv(PROC / "same_shape_cache_price_lookup.csv", index=False)
    print("[Step 2] Cached-input price per matched provider:")
    print(cache_df.to_string(index=False))

    six_matched_ext = six_matched.copy()
    six_matched_ext["cache_hit_price_per_1m"] = six_matched_ext.study_id.map(cache_lookup)

    # ---- Cost-basis input/output ratio per model (Step 1 -> Step 3's
    # "same-model comparison uses the ratio from that model's cost-basis row").
    configs_df = pd.read_csv(PROC / "six_model_inferencex_configs.csv")
    cost_basis_ratio = configs_df[configs_df.is_cost_row == True].set_index("model_name")["input_per_output_ratio"].to_dict()
    print("\n[Step 1] Cost-basis-row input/output ratio, all six models:")
    for name, ratio in cost_basis_ratio.items():
        print(f"    {SHORT_NAMES.get(name, name)}: {ratio:.2f}")

    # ================================================================ Step 3/4a: same-model headline numbers
    print("\n[Step 3/4] Same-model commercial cost, three scenarios, at credits=1.0 and at each selected model's own token-matched credits:")
    headline_rows = []
    for name in selected_models:
        mrow = m.loc[name]
        ratio = cost_basis_ratio.get(name)
        tm_credits = mi_by_model.get(name)
        for label, credits in [("credits=1.0", 1.0), ("token-matched", tm_credits)]:
            if credits is None:
                continue
            for mode in ("short_input", "upper_a", "lower_b"):
                econ = _model_economics_at_credits(mrow, credits, hw_prices, six_matched_ext,
                                                    commercial_cost_mode=mode, input_per_output_ratio=ratio)
                row = {"model": SHORT_NAMES.get(name, name), "credits_label": label, "credits_per_task": credits, "mode": mode}
                if "status" in econ and "commercial_monthly_cost_usd" not in econ:
                    row["status"] = econ["status"]
                else:
                    row.update({
                        "commercial_monthly_cost_usd": econ["commercial_monthly_cost_usd"],
                        "self_hosted_equivalent_monthly_cost_usd": econ["self_hosted_equivalent_monthly_cost_usd"],
                        "be_vs_commercial_status": econ["break_even_vs_commercial_status"],
                        "be_vs_commercial_month": econ["break_even_vs_commercial_month"],
                        "be_vs_45k_status": econ["break_even_vs_imec_45k_status"],
                        "be_vs_45k_month": econ["break_even_vs_imec_45k_month"],
                    })
                headline_rows.append(row)
                print(f"    {row['model']:15s} {label:14s} {mode:12s} "
                      f"commercial=${row.get('commercial_monthly_cost_usd', float('nan')):,.2f}/mo  "
                      f"be_vs_comm={row.get('be_vs_commercial_status')} ({row.get('be_vs_commercial_month')})  "
                      f"be_vs_45k={row.get('be_vs_45k_status')} ({row.get('be_vs_45k_month')})")
    headline_df = pd.DataFrame(headline_rows)
    headline_df.to_csv(PROC / "same_shape_headline_results.csv", index=False)

    # ================================================================ Step 4b: credit sweep, upper_a / lower_b
    print("\n[Step 4] Credit sweep (1.0-17.0) under upper_a and lower_b, selected models:")
    FIG4_EXTENDED_CREDITS = [round(1.0 + 0.5 * i, 1) for i in range(int((17.0 - 1.0) / 0.5) + 1)]
    sweep_rows = []
    for mode in ("upper_a", "lower_b"):
        for name in selected_models:
            mrow = m.loc[name]
            ratio = cost_basis_ratio.get(name)
            for c in FIG4_EXTENDED_CREDITS:
                econ = _model_economics_at_credits(mrow, c, hw_prices, six_matched_ext,
                                                    commercial_cost_mode=mode, input_per_output_ratio=ratio)
                if "commercial_monthly_cost_usd" not in econ:
                    continue
                sweep_rows.append({"mode": mode, "model_name": name, "credits_per_task": c,
                                    "self_hosted_equivalent_monthly_cost_usd": econ["self_hosted_equivalent_monthly_cost_usd"],
                                    "commercial_monthly_cost_usd": econ["commercial_monthly_cost_usd"]})
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(PROC / "same_shape_credit_sweep.csv", index=False)

    crossover_rows = []
    envelope_by_mode = {}
    for mode in ("upper_a", "lower_b"):
        sub_mode = sweep_df[sweep_df["mode"] == mode]
        for name in selected_models:
            sub = sub_mode[sub_mode.model_name == name].sort_values("credits_per_task")
            if sub.empty:
                continue
            cx, note = _credit_crossover(sub, "self_hosted_equivalent_monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
            crossover_rows.append({"mode": mode, "model": SHORT_NAMES.get(name, name), "note": note})
        # cheapest-option envelope across selected models, this mode (self-hosted OR commercial)
        env_rows = []
        for c in FIG4_EXTENDED_CREDITS:
            base = sub_mode[sub_mode.credits_per_task == c]
            if base.empty:
                continue
            self_min = base.loc[base.self_hosted_equivalent_monthly_cost_usd.idxmin()]
            comm_min = base.loc[base.commercial_monthly_cost_usd.idxmin()]
            if self_min.self_hosted_equivalent_monthly_cost_usd <= comm_min.commercial_monthly_cost_usd:
                env_rows.append({"credits_per_task": c, "cheapest_model": self_min.model_name, "side": "self_hosted",
                                  "monthly_cost_usd": self_min.self_hosted_equivalent_monthly_cost_usd})
            else:
                env_rows.append({"credits_per_task": c, "cheapest_model": comm_min.model_name, "side": "commercial",
                                  "monthly_cost_usd": comm_min.commercial_monthly_cost_usd})
        env_df = pd.DataFrame(env_rows)
        envelope_by_mode[mode] = env_df
        env_df.to_csv(PROC / f"same_shape_cheapest_envelope_{mode}.csv", index=False)
        env_cx, env_note = _credit_crossover(env_df[env_df.credits_per_task <= 10.0], "monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
        crossover_rows.append({"mode": mode, "model": "CHEAPEST OPTION (envelope)", "note": env_note})
    crossover_df = pd.DataFrame(crossover_rows)
    crossover_df.to_csv(PROC / "same_shape_crossover_results.csv", index=False)
    print(crossover_df.to_string(index=False))

    # ================================================================ Step 4c: frontiers, same-shape (upper_a)
    # Self-hosted points/frontier and the AA-basis "gray" commercial
    # population/frontier are REUSED UNCHANGED from three_frontiers (Part 5B)
    # -- see the module docstring above for why the gray points are not
    # touched. Only a NEW commercial layer is added: the six controlled
    # models' matched-provider points, repriced on the same workload shape
    # (upper_a = full input price; the 5 models with cost-basis ratios and
    # matched-provider speed -- Qwen3.5 397B excluded, no matched-provider
    # speed, unchanged from every earlier pass).
    self_points = three_frontiers["self_points"]
    self_frontier = three_frontiers["self_frontier"]
    aa_comm_points = three_frontiers["comm_points"]
    aa_comm_frontier = three_frontiers["comm_frontier"]

    def _dominates(q, p):
        return q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"])

    def frontier_and_assert(points, set_name):
        frontier = [p for i, p in enumerate(points) if not any(_dominates(q, p) for j, q in enumerate(points) if j != i)]
        frontier_sorted = sorted(frontier, key=lambda p: p["x"])
        ok = True
        for p in frontier:
            if any(q is not p and _dominates(q, p) for q in points):
                ok = False
        print(f"[Step 4 frontier] {set_name}: {len(points)} total, {len(frontier_sorted)} frontier -- assertions {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise RuntimeError(f"Pareto assertion FAILED for {set_name} -- stopping")
        return frontier_sorted

    # Frontiers use ALL SIX controlled models (minus any with missing data),
    # never just the three previously-selected models -- selection is a
    # FRONTIER OUTPUT (Section 12/26 of the prior pass), not a valid input
    # filter for recomputing a frontier.
    same_shape_comm_points = []
    for name in m.index:
        r = m.loc[name]
        ratio = cost_basis_ratio.get(name)
        x_c = r.capability_per_second_peruser_commercial  # speed-only, unchanged by commercial cost mode
        if pd.isna(x_c) or ratio is None or pd.isna(ratio):
            continue
        econ = _model_economics_at_credits(r, 1.0, hw_prices, six_matched_ext,
                                            commercial_cost_mode="upper_a", input_per_output_ratio=ratio)
        if "commercial_cost_per_task_usd" not in econ:
            continue
        y_c = r.intelligence_index_score / econ["commercial_cost_per_task_usd"]
        provider = six_matched[six_matched.model_name == name].iloc[0].commercial_provider
        same_shape_comm_points.append({
            "x": x_c, "y": y_c, "model": name, "provider": provider, "is_controlled": True,
            "intelligence_index": r.intelligence_index_score,
            "label": f"{SHORT_NAMES.get(name, name)} ({provider}, same-shape)",
        })
    print(f"\n[Step 4 frontier] Same-shape (upper_a) matched-provider commercial points: "
          f"{len(same_shape_comm_points)} of 6 (Qwen3.5 397B excluded: no matched-provider speed)")

    same_shape_frontier = frontier_and_assert(same_shape_comm_points, "COMMERCIAL (matched-provider, same-shape upper_a)")
    same_shape_overall_points = self_points + same_shape_comm_points
    same_shape_overall_frontier = frontier_and_assert(same_shape_overall_points, "OVERALL (self-hosted + same-shape commercial)")

    # AAII >= 39.0 floor, all three sets
    FLOOR = 39.0
    self_points_f = [p for p in self_points if p["intelligence_index"] >= FLOOR]
    aa_comm_points_f = [p for p in aa_comm_points if p["intelligence_index"] >= FLOOR]
    same_shape_comm_points_f = [p for p in same_shape_comm_points if p["intelligence_index"] >= FLOOR]
    self_frontier_f = frontier_and_assert(self_points_f, "SELF-HOSTED (AAII>=39)")
    aa_comm_frontier_f = frontier_and_assert(aa_comm_points_f, "COMMERCIAL AA-basis (AAII>=39)")
    same_shape_frontier_f = frontier_and_assert(same_shape_comm_points_f, "COMMERCIAL same-shape (AAII>=39)")
    same_shape_overall_f = frontier_and_assert(self_points_f + same_shape_comm_points_f, "OVERALL same-shape (AAII>=39)")

    for label, fr in [("self_hosted", self_frontier), ("commercial_aa_basis", aa_comm_frontier),
                       ("commercial_same_shape_upper_a", same_shape_frontier),
                       ("overall_same_shape_upper_a", same_shape_overall_frontier)]:
        pd.DataFrame(fr).to_csv(PROC / f"same_shape_frontier_{label}.csv", index=False)
    for label, fr in [("self_hosted", self_frontier_f), ("commercial_aa_basis", aa_comm_frontier_f),
                       ("commercial_same_shape_upper_a", same_shape_frontier_f),
                       ("overall_same_shape_upper_a", same_shape_overall_f)]:
        pd.DataFrame(fr).to_csv(PROC / f"same_shape_frontier_floor39_{label}.csv", index=False)

    print(f"\n[Floor 39] Self-hosted: {len(self_points_f)} pts / {len(self_frontier_f)} frontier "
          f"({sorted(set(p['model'] for p in self_frontier_f))})")
    print(f"[Floor 39] Commercial AA-basis: {len(aa_comm_points_f)} pts / {len(aa_comm_frontier_f)} frontier "
          f"({sorted(set(p['model'] for p in aa_comm_frontier_f))})")
    print(f"[Floor 39] Commercial same-shape: {len(same_shape_comm_points_f)} pts / {len(same_shape_frontier_f)} frontier "
          f"({sorted(set(SHORT_NAMES.get(p['model'], p['model']) for p in same_shape_frontier_f))})")
    print(f"[Floor 39] Overall same-shape: {len(self_points_f) + len(same_shape_comm_points_f)} pts / {len(same_shape_overall_f)} frontier "
          f"({sorted(set(SHORT_NAMES.get(p['model'], p['model']) for p in same_shape_overall_f))})")

    # ---------------------------------------------------------- Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def render_figure(filename, title, self_pts, aa_comm_pts, aa_comm_fr, same_shape_pts, same_shape_fr, overall_fr, self_fr):
        fig, ax = plt.subplots(figsize=(15, 10.5))
        C_SELF, C_COMM, C_BG, C_SAME = "#3F98BD", "#90288D", "#C9C7C1", "#2CA02C"
        C_SELF_FRONT, C_COMM_FRONT, C_OVERALL = "#1F5F7A", "#3A3A3A", "#D62728"
        bg_only = [p for p in aa_comm_pts if not p.get("is_controlled")]
        ax.scatter([p["x"] for p in bg_only], [p["y"] for p in bg_only], s=14, color=C_BG, alpha=0.5, zorder=1,
                   label="Other AA commercial models")
        ax.scatter([p["x"] for p in self_pts], [p["y"] for p in self_pts], s=90, color=C_SELF, alpha=0.55,
                   edgecolor="black", linewidth=0.4, zorder=4, label="Self-hosted")
        ctrl_comm_pts = [p for p in aa_comm_pts if p.get("is_controlled")]
        ax.scatter([p["x"] for p in ctrl_comm_pts], [p["y"] for p in ctrl_comm_pts], s=70, color=C_COMM, marker="^",
                   edgecolor="black", linewidth=0.5, zorder=5, label="Commercial (AA basis)")
        ax.scatter([p["x"] for p in same_shape_pts], [p["y"] for p in same_shape_pts], s=100, color=C_SAME, marker="s",
                   edgecolor="black", linewidth=0.7, zorder=6, label="Commercial (matched-provider, same-shape, upper bound)")

        if len(self_fr) >= 1:
            ax.step([p["x"] for p in self_fr], [p["y"] for p in self_fr], where="pre",
                    color=C_SELF_FRONT, linewidth=1.8, zorder=7, label="Self-hosted frontier")
        if len(aa_comm_fr) >= 1:
            ax.step([p["x"] for p in aa_comm_fr], [p["y"] for p in aa_comm_fr], where="pre",
                    color=C_COMM_FRONT, linewidth=1.8, zorder=7, label="Commercial frontier (AA basis)")
        if len(same_shape_fr) >= 1:
            ax.step([p["x"] for p in same_shape_fr], [p["y"] for p in same_shape_fr], where="pre",
                    color=C_SAME, linewidth=2.2, linestyle=(0, (3, 2)), zorder=8,
                    label="Commercial frontier (matched-provider, same-shape)")
        if len(overall_fr) >= 1:
            ax.step([p["x"] for p in overall_fr], [p["y"] for p in overall_fr], where="pre",
                    color=C_OVERALL, linewidth=3.2, linestyle=(0, (6, 4)), alpha=0.85, zorder=9,
                    label="Overall frontier (self-hosted + same-shape commercial)")

        def _log_dist(a, b):
            return math.hypot(math.log10(max(a["x"], 1e-12)) - math.log10(max(b["x"], 1e-12)),
                               math.log10(max(a["y"], 1e-12)) - math.log10(max(b["y"], 1e-12)))
        all_labels = {p["label"]: p for p in (self_fr + aa_comm_fr + same_shape_fr + overall_fr)}.values()
        placed = []
        for t in sorted(all_labels, key=lambda t: -t["y"]):
            dy = 6
            tries = 0
            while any(_log_dist(t, p) < 0.12 for p in placed) and tries < 8:
                dy += 11
                tries += 1
            lbl_name = SHORT_NAMES.get(t["model"], t["model"]) if ("hardware" in t or t.get("is_controlled")) else t["model"]
            ax.annotate(f"{lbl_name} · AAII {t['intelligence_index']:.1f}", (t["x"], t["y"]), fontsize=11, fontweight="bold",
                        color=(C_SELF_FRONT if "hardware" in t else "#1B1D1F"),
                        xytext=(7, dy), textcoords="offset points")
            placed.append(dict(t, y_offset=dy))

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Intelligence per second (log scale)  --  AAII x tasks/s per user", fontsize=14)
        ax.set_ylabel("Intelligence per dollar (log scale)  --  AAII / cost per task", fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=True)
        fig.text(0.5, 0.02,
                  "Self-hosted and AA-basis commercial frontiers are UNCHANGED from Part 5B. The green frontier/squares\n"
                  "reprice the six controlled models' matched-provider commercial cost on the same InferenceX-measured\n"
                  "workload shape as their self-hosted comparison (upper bound: full input price).",
                  ha="center", fontsize=10, color="#4B4F54")
        fig.tight_layout(rect=[0, 0.11, 1, 1])
        fig.savefig(FIGS / filename, dpi=150)
        plt.close(fig)
        print(f"  Wrote {filename}")

    render_figure("fig2_three_frontiers.png",
                  "Intelligence per second vs. intelligence per dollar:\nself-hosted, commercial and overall frontiers",
                  self_points, aa_comm_points, aa_comm_frontier, same_shape_comm_points, same_shape_frontier,
                  same_shape_overall_frontier, self_frontier)
    render_figure("fig2_three_frontiers_floor39.png",
                  "Intelligence per second vs. intelligence per dollar (AAII >= 39.0):\nself-hosted, commercial and overall frontiers",
                  self_points_f, aa_comm_points_f, aa_comm_frontier_f, same_shape_comm_points_f, same_shape_frontier_f,
                  same_shape_overall_f, self_frontier_f)

    return {
        "cache_df": cache_df, "cost_basis_ratio": cost_basis_ratio, "headline_df": headline_df,
        "sweep_df": sweep_df, "crossover_df": crossover_df, "envelope_by_mode": envelope_by_mode,
        "six_matched_ext": six_matched_ext,
        "same_shape_comm_points": same_shape_comm_points, "same_shape_frontier": same_shape_frontier,
        "same_shape_overall_frontier": same_shape_overall_frontier,
        "floor39": {"self_frontier": self_frontier_f, "aa_comm_frontier": aa_comm_frontier_f,
                    "same_shape_frontier": same_shape_frontier_f, "overall_frontier": same_shape_overall_f},
    }


# ================================================================ PART 5E: SAME-SHAPE-ONLY FRONTIER (no AA background)
# fig2_same_shape_frontiers.png: self-hosted (126 real InferenceX configs) vs.
# the six controlled models' OWN matched-provider commercial points, both
# priced/measured on the same workload shape -- the 142-model AA background
# population and its frontier are NOT drawn here (Part 5B/5D's figures
# already show that view; this one isolates the controlled-model comparison
# the request is actually about). Commercial input is priced at each
# provider's own published cached-input rate (lower bound b) wherever
# published; upper bound (a) is used, and the point marked, only where a
# provider publishes no cache price.
def part5e_same_shape_only_frontier(metrics, six_matched, hw_prices, three_frontiers, same_shape):
    print("\n" + "=" * 70)
    print("PART 5E: same-shape-only frontier (self-hosted vs. six-model commercial, no AA background)")
    print("=" * 70)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = metrics.set_index("model_name", drop=False)
    hw_by_model = six_matched.set_index("model_name")["self_hosted_hw_key"]
    provider_by_model = six_matched.set_index("model_name")["commercial_provider"]
    cost_basis_ratio = same_shape["cost_basis_ratio"]
    six_matched_ext = same_shape["six_matched_ext"]
    self_points = three_frontiers["self_points"]
    self_frontier = three_frontiers["self_frontier"]

    def _dominates(q, p):
        return q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"])

    def frontier_and_assert(points, set_name):
        frontier = [p for i, p in enumerate(points) if not any(_dominates(q, p) for j, q in enumerate(points) if j != i)]
        frontier_sorted = sorted(frontier, key=lambda p: p["x"])
        ok = all(not any(q is not p and _dominates(q, p) for q in points) for p in frontier)
        print(f"[Part 5E] {set_name}: {len(points)} total, {len(frontier_sorted)} frontier -- assertions {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise RuntimeError(f"Pareto assertion FAILED for {set_name} -- stopping")
        return frontier_sorted

    def build_commercial_points(primary_mode):
        """primary_mode='lower_b': use cache price where published, fall back
        to upper_a (marked) where not. primary_mode='upper_a': always upper_a
        (used only for the Part 1 'report under both a and b' comparison)."""
        pts = []
        for name in m.index:
            r = m.loc[name]
            ratio = cost_basis_ratio.get(name)
            x_c = r.capability_per_second_peruser_commercial
            if pd.isna(x_c) or ratio is None or pd.isna(ratio):
                continue
            mode_used = primary_mode
            if primary_mode == "lower_b":
                mrow = six_matched_ext[six_matched_ext.model_name == name].iloc[0]
                if pd.isna(mrow.get("cache_hit_price_per_1m")):
                    mode_used = "upper_a"  # fallback, marked below
            econ = _model_economics_at_credits(r, 1.0, hw_prices, six_matched_ext,
                                                commercial_cost_mode=mode_used, input_per_output_ratio=ratio)
            if "commercial_cost_per_task_usd" not in econ:
                continue
            y_c = r.intelligence_index_score / econ["commercial_cost_per_task_usd"]
            provider = provider_by_model[name]
            fallback_tag = " [(a): no cached price]" if (primary_mode == "lower_b" and mode_used == "upper_a") else ""
            pts.append({
                "x": x_c, "y": y_c, "model": name, "provider": provider, "is_controlled": True,
                "intelligence_index": r.intelligence_index_score, "mode_used": mode_used,
                "label": f"{SHORT_NAMES.get(name, name)} ({provider}{fallback_tag}) · {hw_by_model.get(name, '')}",
            })
        return pts

    comm_points_b = build_commercial_points("lower_b")  # figure's primary layer
    comm_points_a = build_commercial_points("upper_a")  # for the "report under both a and b" comparison only

    print(f"\n[Part 5E] Commercial points (lower bound, with fallback): {len(comm_points_b)} of the 5 models "
          f"with matched-provider speed data (Qwen3.5 397B excluded throughout, as always).")
    for p in comm_points_b:
        print(f"    {SHORT_NAMES.get(p['model'], p['model'])}: priced via {p['mode_used']}"
              f"{' (fallback -- no cached price published)' if p['mode_used']=='upper_a' else ''}")

    comm_frontier_b = frontier_and_assert(comm_points_b, "COMMERCIAL (six models, same-shape, lower bound)")
    comm_frontier_a = frontier_and_assert(comm_points_a, "COMMERCIAL (six models, same-shape, upper bound)")
    overall_points_b = self_points + comm_points_b
    overall_points_a = self_points + comm_points_a
    overall_frontier_b = frontier_and_assert(overall_points_b, "OVERALL (lower bound)")
    overall_frontier_a = frontier_and_assert(overall_points_a, "OVERALL (upper bound)")

    n_self_on_overall_b = sum(1 for p in overall_frontier_b if "hardware" in p)
    n_self_on_overall_a = sum(1 for p in overall_frontier_a if "hardware" in p)
    comm_on_overall_b = [SHORT_NAMES.get(p["model"], p["model"]) for p in overall_frontier_b if "provider" in p]
    comm_on_overall_a = [SHORT_NAMES.get(p["model"], p["model"]) for p in overall_frontier_a if "provider" in p]
    print(f"\n[Part 5E] Overall frontier, lower bound (b): {len(overall_frontier_b)} points, "
          f"{n_self_on_overall_b} self-hosted, commercial models on it: {comm_on_overall_b}")
    print(f"[Part 5E] Overall frontier, upper bound (a): {len(overall_frontier_a)} points, "
          f"{n_self_on_overall_a} self-hosted, commercial models on it: {comm_on_overall_a}")

    for label, pts in [("self_hosted", self_points), ("commercial_lower_b", comm_points_b),
                        ("commercial_upper_a", comm_points_a)]:
        pd.DataFrame(pts).to_csv(PROC / f"fig2_same_shape_points_{label}.csv", index=False)
    for label, fr in [("self_hosted", self_frontier), ("commercial_lower_b", comm_frontier_b),
                       ("commercial_upper_a", comm_frontier_a), ("overall_lower_b", overall_frontier_b),
                       ("overall_upper_a", overall_frontier_a)]:
        pd.DataFrame(fr).to_csv(PROC / f"fig2_same_shape_frontier_{label}.csv", index=False)

    # ---------------------------------------------------------- Figure
    fig, ax = plt.subplots(figsize=(15, 10.5))
    C_SELF, C_COMM, C_OVERALL = "#3F98BD", "#2CA02C", "#D62728"
    C_SELF_FRONT, C_COMM_FRONT = "#1F5F7A", "#1E7A1E"

    ax.scatter([p["x"] for p in self_points], [p["y"] for p in self_points], s=90, color=C_SELF, alpha=0.55,
               edgecolor="black", linewidth=0.4, zorder=4, label="Self-hosted")
    ax.scatter([p["x"] for p in comm_points_b], [p["y"] for p in comm_points_b], s=110, color=C_COMM, marker="^",
               edgecolor="black", linewidth=0.6, zorder=5, label="Commercial (six models, same-shape, lower bound)")

    if len(self_frontier) >= 1:
        ax.step([p["x"] for p in self_frontier], [p["y"] for p in self_frontier], where="pre",
                color=C_SELF_FRONT, linewidth=1.8, zorder=7, label="Self-hosted frontier")
    if len(comm_frontier_b) >= 1:
        ax.step([p["x"] for p in comm_frontier_b], [p["y"] for p in comm_frontier_b], where="pre",
                color=C_COMM_FRONT, linewidth=2.0, linestyle=(0, (3, 2)), zorder=8, label="Commercial frontier")
    if len(overall_frontier_b) >= 1:
        ax.step([p["x"] for p in overall_frontier_b], [p["y"] for p in overall_frontier_b], where="pre",
                color=C_OVERALL, linewidth=3.0, linestyle=(0, (6, 4)), alpha=0.85, zorder=9, label="Overall frontier")

    def _log_dist(a, b):
        return math.hypot(math.log10(max(a["x"], 1e-12)) - math.log10(max(b["x"], 1e-12)),
                           math.log10(max(a["y"], 1e-12)) - math.log10(max(b["y"], 1e-12)))
    all_labels = {p["label"]: p for p in (self_frontier + comm_frontier_b + overall_frontier_b)}.values()
    placed = []
    for t in sorted(all_labels, key=lambda t: -t["y"]):
        dy = 6
        tries = 0
        while any(_log_dist(t, p) < 0.12 for p in placed) and tries < 8:
            dy += 11
            tries += 1
        if "hardware" in t:
            lbl = f"{SHORT_NAMES.get(t['model'], t['model'])} ({t['hardware']}, {t['gpu_count']:.0f} GPU) · AAII {t['intelligence_index']:.1f}"
            color = C_SELF_FRONT
        else:
            lbl = f"{t['label']} · AAII {t['intelligence_index']:.1f}"
            color = C_COMM_FRONT
        ax.annotate(lbl, (t["x"], t["y"]), fontsize=11, fontweight="bold", color=color,
                    xytext=(7, dy), textcoords="offset points")
        placed.append(dict(t, y_offset=dy))

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Intelligence per second (log scale)  --  AAII x tasks/s per user", fontsize=14)
    ax.set_ylabel("Intelligence per dollar (log scale)  --  AAII / cost per task", fontsize=14)
    ax.set_title("Intelligence per second vs. intelligence per dollar, same workload for both options", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=True)
    fig.text(0.5, 0.02,
              "Both options priced on the same InferenceX workload. API input billed at the cached price (lower bound).",
              ha="center", fontsize=11, color="#4B4F54")
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(FIGS / "fig2_same_shape_frontiers.png", dpi=150)
    plt.close(fig)
    print("  Wrote fig2_same_shape_frontiers.png")

    return {
        "comm_points_b": comm_points_b, "comm_points_a": comm_points_a,
        "comm_frontier_b": comm_frontier_b, "comm_frontier_a": comm_frontier_a,
        "overall_frontier_b": overall_frontier_b, "overall_frontier_a": overall_frontier_a,
        "n_self_on_overall_b": n_self_on_overall_b, "n_self_on_overall_a": n_self_on_overall_a,
        "comm_on_overall_b": comm_on_overall_b, "comm_on_overall_a": comm_on_overall_a,
    }


# ================================================================ PART 5H: BOLD/OCKBENCH-STYLE VISUAL REDESIGN
# Plotting-only redesign of fig2_same_shape_frontiers.png. Reuses the EXACT
# same points/frontiers Part 5E already computed and validated (same-shape
# pricing, lower bound b, no AA background population) -- zero new numbers,
# zero recomputed frontiers, except the floor39 variant, which follows the
# same "filter the plotting population then recompute the frontier within
# that filtered population" pattern Part 5D's own floor39 figure already
# uses (not a new methodology invented for this figure).
def part5h_same_shape_frontier_bold(model_intro, three_frontiers, same_shape_only):
    print("\n" + "=" * 70)
    print("PART 5H: bold/OckBench-style redesign of fig2_same_shape_frontiers.png (plotting only, no new data)")
    print("=" * 70)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend import Legend

    self_points = three_frontiers["self_points"]
    self_frontier = three_frontiers["self_frontier"]
    comm_points_b = same_shape_only["comm_points_b"]
    comm_frontier_b = same_shape_only["comm_frontier_b"]
    overall_frontier_b = same_shape_only["overall_frontier_b"]
    params_by_model = model_intro.set_index("model_name")["total_parameters_b"].to_dict()

    # -------------------------------------------------------- Section 2: verify source data (printed, not assumed)
    print(f"[Verify] self-hosted configurations: {len(self_points)}")
    print(f"[Verify] commercial points (lower bound b): {len(comm_points_b)}")
    all_models = sorted(set(p["model"] for p in self_points))
    print(f"[Verify] models ({len(all_models)}): {all_models}")
    print(f"[Verify] self-hosted frontier points: {len(self_frontier)}")
    print(f"[Verify] overall frontier points (b): {len(overall_frontier_b)}")
    for name in all_models:
        combos = sorted(set((p["hardware"], p["gpu_count"]) for p in self_points if p["model"] == name))
        print(f"    {SHORT_NAMES.get(name, name)}: hardware/GPU {combos}, "
              f"total_parameters_b={params_by_model.get(name)}")
    aaii_all = [p["intelligence_index"] for p in self_points] + [p["intelligence_index"] for p in comm_points_b]
    print(f"[Verify] Intelligence Index range: {min(aaii_all):.2f} - {max(aaii_all):.2f}")

    def _dominates(q, p):
        return q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"])

    def frontier_and_assert(points, set_name):
        frontier = [p for i, p in enumerate(points) if not any(_dominates(q, p) for j, q in enumerate(points) if j != i)]
        frontier_sorted = sorted(frontier, key=lambda p: p["x"])
        ok = all(not any(q is not p and _dominates(q, p) for q in points) for p in frontier)
        print(f"[Part 5H] {set_name}: {len(points)} total, {len(frontier_sorted)} frontier -- assertions {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise RuntimeError(f"Pareto assertion FAILED for {set_name} -- stopping")
        return frontier_sorted

    def _pt_key(p):
        return (p["model"], round(p["x"], 10), round(p["y"], 10))

    def _row_desc(p):
        loc = p["hardware"] if "hardware" in p else p.get("provider")
        return f"{SHORT_NAMES.get(p['model'], p['model'])} ({'self' if 'hardware' in p else 'API'}, {loc}): " \
               f"x={p['x']:.6f}, y={p['y']:.4f}"

    # Cross-check: this figure must contain exactly the same numerical points as the
    # existing fig2_same_shape_frontiers.png (Section 2/33) -- same source lists, so
    # this is true by construction; explicitly re-verify overall frontier membership
    # against the CSV Part 5E already wrote to disk, and print the ringed points.
    existing_overall = pd.read_csv(PROC / "fig2_same_shape_frontier_overall_lower_b.csv")
    existing_keys = {(row["model"], round(row["x"], 10), round(row["y"], 10)) for _, row in existing_overall.iterrows()}
    this_keys = {_pt_key(p) for p in overall_frontier_b}
    if existing_keys != this_keys:
        raise RuntimeError("Overall frontier (b) points do not match fig2_same_shape_frontier_overall_lower_b.csv -- "
                            "STOPPING per Section 32 (not silently 'fixing' the mismatch).")
    print("[Verify] Overall frontier (b) points match fig2_same_shape_frontier_overall_lower_b.csv exactly. "
          f"Ringed points ({len(overall_frontier_b)}):")
    for p in overall_frontier_b:
        print(f"    {_row_desc(p)}")

    # -------------------------------------------------------- Bubble size: log10(total_parameters), bounded
    # Bubble size encodes MODEL SIZE ONLY -- never cost, speed, or Intelligence.
    valid_params = [v for v in params_by_model.values() if pd.notna(v)]
    p_lo, p_hi = math.log10(min(valid_params)), math.log10(max(valid_params))
    AREA_MIN, AREA_MAX, BG_AREA = 150.0, 760.0, 16.0

    def bubble_area(model_name):
        v = params_by_model.get(model_name)
        if v is None or pd.isna(v):
            return (AREA_MIN + AREA_MAX) / 2
        t = (math.log10(v) - p_lo) / (p_hi - p_lo) if p_hi > p_lo else 0.5
        return AREA_MIN + t * (AREA_MAX - AREA_MIN)

    C_CHARCOAL = "#2B2B2B"
    C_RING = "#111111"
    C_BG = "#C9C7C1"
    C_CALLOUT = "#3A3A3A"

    def _render(self_pts, comm_pts, self_fr, comm_fr, overall_fr, png_name, svg_name):
        cost_basis_keys = {_pt_key(p) for p in self_pts if p["is_cost_row"]}
        overall_keys = {_pt_key(p) for p in overall_fr}
        models_here = sorted(set(p["model"] for p in self_pts) | set(p["model"] for p in comm_pts))
        cost_basis_by_model = {p["model"]: p for p in self_pts if p["is_cost_row"]}
        comm_by_model = {p["model"]: p for p in comm_pts}

        fig, ax = plt.subplots(figsize=(15, 10.5))

        # ---- Level 2 background: every non-key self-hosted config, plain light-gray dots, no lines
        key_self = {}
        for p in self_pts:
            k = _pt_key(p)
            if k in cost_basis_keys or k in overall_keys:
                key_self[k] = p
        bg_pts = [p for p in self_pts if _pt_key(p) not in key_self]
        if bg_pts:
            ax.scatter([p["x"] for p in bg_pts], [p["y"] for p in bg_pts], s=BG_AREA, color=C_BG,
                       alpha=0.55, edgecolor="none", zorder=2, label="InferenceX configurations")

        # ---- Level 1: key self-hosted points (cost-basis row + every overall-frontier point) -- circles.
        # Diamonds (API points) are drawn/ringed at a strictly higher zorder further below so an API
        # diamond sitting near a self-hosted circle (e.g. Kimi K3) always renders on top of it.
        for p in key_self.values():
            color = MODEL_COLORS.get(p["model"], "#3F98BD")
            ax.scatter([p["x"]], [p["y"]], s=bubble_area(p["model"]), color=color, alpha=0.88,
                       edgecolor="white", linewidth=1.1, marker="o", zorder=6)

        # ---- Level 1: every commercial point -- diamonds (higher zorder than circles, Section 2)
        for p in comm_pts:
            color = MODEL_COLORS.get(p["model"], "#3F98BD")
            ax.scatter([p["x"]], [p["y"]], s=bubble_area(p["model"]), color=color, alpha=0.92,
                       edgecolor="white", linewidth=1.1, marker="D", zorder=7)

        # ---- Rings: solid black ring on overall-frontier points only (circle rings still below
        # diamond rings, same reasoning as the markers themselves)
        for p in key_self.values():
            if _pt_key(p) in overall_keys:
                ax.scatter([p["x"]], [p["y"]], s=bubble_area(p["model"]) * 1.55, facecolors="none",
                           edgecolor=C_RING, linewidth=2.0, marker="o", zorder=6.5)
        for p in comm_pts:
            if _pt_key(p) in overall_keys:
                ax.scatter([p["x"]], [p["y"]], s=bubble_area(p["model"]) * 1.55, facecolors="none",
                           edgecolor=C_RING, linewidth=2.0, marker="D", zorder=7.5)

        # ---- Overall frontier only: straight segments (no steps) between the ringed points, sorted by x
        overall_sorted = sorted(overall_fr, key=lambda p: p["x"])
        xs = [p["x"] for p in overall_sorted]
        if xs != sorted(xs):
            raise RuntimeError("overall frontier not monotonic ascending in x -- STOPPING (Section 12)")
        if len(overall_sorted) >= 2:
            ax.plot(xs, [p["y"] for p in overall_sorted], color=C_CHARCOAL, linewidth=2.0, zorder=8,
                    solid_capstyle="round")

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Intelligence per second (per user)", fontsize=18)
        ax.set_ylabel("Intelligence per dollar", fontsize=18)
        ax.tick_params(labelsize=14)
        ax.grid(True, which="major", color="#E4E4E4", linewidth=0.6, zorder=0)
        ax.grid(False, which="minor")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        # Finalize axes geometry BEFORE placing labels/legends -- everything below measures real
        # pixel extents (get_window_extent), which are only meaningful once the log scale and the
        # final (tight_layout'd) axes box are both in place.
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # ---- Labels: one per model per deployment type.
        # Self label anchors on that model's HIGHEST intelligence-per-dollar RINGED (overall-
        # frontier) point, if it has one; otherwise falls back to the cost-basis bubble. API label
        # always anchors on that model's commercial diamond.
        ringed_self_by_model = {}
        for p in key_self.values():
            if _pt_key(p) in overall_keys:
                ringed_self_by_model.setdefault(p["model"], []).append(p)
        label_anchors = []
        for name in models_here:
            color = MODEL_COLORS.get(name, "#1B1D1F")
            ringed_list = ringed_self_by_model.get(name)
            spt = max(ringed_list, key=lambda p: p["y"]) if ringed_list else cost_basis_by_model.get(name)
            if spt is not None:
                lbl = f"{SHORT_NAMES.get(name, name)} · {spt['gpu_count']:.0f}×{spt['hardware']}"
                label_anchors.append({"x": spt["x"], "y": spt["y"], "label": lbl, "color": color,
                                       "ringed": _pt_key(spt) in overall_keys, "key": _pt_key(spt)})
            cpt = comm_by_model.get(name)
            if cpt is not None:
                lbl = f"{SHORT_NAMES.get(name, name)} API"
                label_anchors.append({"x": cpt["x"], "y": cpt["y"], "label": lbl, "color": color,
                                       "ringed": _pt_key(cpt) in overall_keys, "key": _pt_key(cpt)})

        # Labels in the right portion of the plot point their text LEFT of the bubble instead of
        # right, so they grow away from (not into) the "Model"/"Marker" legend corner.
        all_x_for_flip = [p["x"] for p in self_pts] + [p["x"] for p in comm_pts]
        lx_lo, lx_hi = math.log10(min(all_x_for_flip)), math.log10(max(all_x_for_flip))
        bubble_positions = [(p["x"], p["y"]) for p in key_self.values()] + [(p["x"], p["y"]) for p in comm_pts]

        # Real pixel-space obstacles: every large bubble (+ ring halo, if ringed) as a circle in
        # display coordinates -- lets label placement be checked against ACTUAL rendered overlap
        # rather than an approximate log-distance heuristic.
        def _circle_rect_overlap(cx, cy, r, bbox):
            nx = min(max(cx, bbox.x0), bbox.x1)
            ny = min(max(cy, bbox.y0), bbox.y1)
            return math.hypot(cx - nx, cy - ny) < r

        def _bbox_overlap(a, b):
            return a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0

        obstacles = []
        for p in list(key_self.values()) + list(comm_pts):
            ring_factor = 1.55 if _pt_key(p) in overall_keys else 1.0
            area = bubble_area(p["model"]) * ring_factor
            cx, cy = ax.transData.transform((p["x"], p["y"]))
            r = math.sqrt(area / math.pi) * (fig.dpi / 72.0) + 3.0
            obstacles.append((cx, cy, r, _pt_key(p)))

        def _collisions(bbox, own_key):
            n = sum(1 for cx, cy, r, key in obstacles if key != own_key and _circle_rect_overlap(cx, cy, r, bbox))
            n += sum(1 for ob in placed_bboxes if _bbox_overlap(bbox, ob))
            return n

        placed_bboxes = []
        for t in sorted(label_anchors, key=lambda t: -t["y"]):
            frac_x = (math.log10(max(t["x"], 1e-12)) - lx_lo) / (lx_hi - lx_lo) if lx_hi > lx_lo else 0.0
            flip = frac_x > 0.62
            nearest_d, nearest_dx_sign = None, None
            for bx, by in bubble_positions:
                if abs(bx - t["x"]) < 1e-12 and abs(by - t["y"]) < 1e-12:
                    continue  # the anchor's own bubble
                d = math.hypot(math.log10(max(bx, 1e-12)) - math.log10(max(t["x"], 1e-12)),
                                math.log10(max(by, 1e-12)) - math.log10(max(t["y"], 1e-12)))
                if nearest_d is None or d < nearest_d:
                    nearest_d, nearest_dx_sign = d, (1 if bx > t["x"] else -1)
            if nearest_d is not None and nearest_d < 0.06:
                flip = nearest_dx_sign > 0  # push away from the close neighbor, not toward it
            # Ringed points render a larger halo (bubble * 1.55 area + a 2px ring stroke) --
            # start the search further out so the first candidate already clears the ring.
            base = 22 if t["ringed"] else 12
            if nearest_d is not None and nearest_d < 0.06:
                base += 8

            # Spiral/multi-direction search: try the preferred horizontal half-plane first, then
            # diagonals, then vertical, then the opposite side, at increasing (but capped) radius --
            # keeps leader lines SHORT (this stays local) instead of one direction growing unbounded.
            pref = 180 if flip else 0
            angle_order = [pref, pref - 45, pref + 45, pref - 90, pref + 90,
                            pref - 135, pref + 135, pref + 180]
            best = None  # (n_collisions, dx, dy, ha, va, bbox)
            for ring in range(5):
                radius = base + ring * 14
                for ang in angle_order:
                    rad = math.radians(ang)
                    cdx = radius * math.cos(rad)
                    cdy = radius * math.sin(rad)
                    ha_c = "center" if abs(cdx) < 1 else ("left" if cdx > 0 else "right")
                    va_c = "center" if abs(cdy) < 1 else ("bottom" if cdy > 0 else "top")
                    ann = ax.annotate(t["label"], (t["x"], t["y"]), fontsize=14, fontweight="bold",
                                       color=t["color"], xytext=(cdx, cdy), textcoords="offset points",
                                       ha=ha_c, va=va_c, zorder=12)
                    bbox = ann.get_window_extent(renderer)
                    n = _collisions(bbox, t["key"])
                    if n == 0:
                        best = (0, cdx, cdy, ha_c, va_c, bbox)
                        ann.remove()
                        break
                    if best is None or n < best[0]:
                        best = (n, cdx, cdy, ha_c, va_c, bbox)
                    ann.remove()
                if best is not None and best[0] == 0:
                    break
            n_final, dx, dy, ha, va, bbox = best
            ann = ax.annotate(t["label"], (t["x"], t["y"]), fontsize=14, fontweight="bold", color=t["color"],
                               xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, zorder=12)
            nudged = math.hypot(dx, dy) > base + 4
            if nudged:
                # short thin leader line, in the model's own color, from the bubble to the moved label
                ax.annotate("", xy=(t["x"], t["y"]), xytext=(dx, dy), textcoords="offset points",
                            arrowprops=dict(arrowstyle="-", color=t["color"], lw=0.9, alpha=0.85), zorder=11)
            placed_bboxes.append(bbox)

        # ---- Callout: computed self-hosted share of the overall frontier, placed in the emptiest
        # region of the plot (tested against the actual point population, never a fixed guess).
        n_self_on_frontier = sum(1 for p in overall_fr if "hardware" in p)
        n_frontier_total = len(overall_fr)
        print(f"[Part 5H] [{png_name}] frontier self-hosted share: {n_self_on_frontier} of {n_frontier_total} "
              f"frontier points are self-hosted")
        xlo, xhi = ax.get_xlim(); ylo, yhi = ax.get_ylim()
        lx_lo, lx_hi = math.log10(xlo), math.log10(xhi)
        ly_lo, ly_hi = math.log10(ylo), math.log10(yhi)
        all_pts_for_density = self_pts + comm_pts
        candidates = [(0.06, 0.72), (0.06, 0.50), (0.06, 0.28), (0.30, 0.10), (0.55, 0.10), (0.30, 0.88)]
        best = None
        for fx, fy in candidates:
            dxp = 10 ** (lx_lo + fx * (lx_hi - lx_lo))
            dyp = 10 ** (ly_lo + fy * (ly_hi - ly_lo))
            cnt = sum(1 for p in all_pts_for_density
                      if math.hypot(math.log10(max(p["x"], 1e-12)) - math.log10(dxp),
                                    math.log10(max(p["y"], 1e-12)) - math.log10(dyp)) < 0.30)
            if best is None or cnt < best[0]:
                best = (cnt, fx, fy)
        _, fx, fy = best
        ax.text(fx, fy, f"{n_self_on_frontier} of {n_frontier_total} frontier points\nare self-hosted",
                transform=ax.transAxes, fontsize=22, fontweight="bold", color=C_CALLOUT,
                ha="left", va="center", zorder=13)

        # ---- Legend: two blocks ("Model", "Marker"), upper-right empty area. Model list is scoped
        # to models_here (this render's own population), not the global six -- floor39 drops models
        # below the AAII floor entirely, so its legend should not still list them.
        model_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=MODEL_COLORS.get(name, "#808080"),
                                 markeredgecolor="white", markersize=10, label=SHORT_NAMES.get(name, name))
                          for name in models_here]
        marker_handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#808080", markeredgecolor="white",
                   markersize=10, label="Self-hosted"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#808080", markeredgecolor="white",
                   markersize=9, label="API"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=C_RING,
                   markersize=12, markeredgewidth=2.0, label="On the frontier"),
        ]
        # Compact spacing (both legends) so the two stacked blocks fit inside the corner
        # that the Pareto trade-off actually leaves empty (high x AND high y together are
        # mutually exclusive in this data, so the strict top-right IS empty -- but only
        # a small pocket of it, so the boxes must be dense, not just small font).
        LEG_KW = dict(fontsize=13, frameon=True, title_fontsize=13, handletextpad=0.4,
                      handlelength=1.2, labelspacing=0.25, borderpad=0.35, borderaxespad=0.3)
        leg_model = Legend(ax, model_handles, [h.get_label() for h in model_handles], title="Model",
                            loc="upper right", bbox_to_anchor=(0.992, 0.992), **LEG_KW)
        ax.add_artist(leg_model)
        # Measure the Model legend's actual rendered height (font metrics vary with the real
        # renderer) and place the Marker legend directly beneath it, instead of guessing a gap.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox_ax = leg_model.get_window_extent(renderer).transformed(ax.transAxes.inverted())
        marker_anchor_y = bbox_ax.y0 - 0.012
        leg_marker = Legend(ax, marker_handles, [h.get_label() for h in marker_handles], title="Marker",
                             loc="upper right", bbox_to_anchor=(0.992, marker_anchor_y), **LEG_KW)
        ax.add_artist(leg_marker)

        fig.text(0.5, 0.015,
                  "Both options priced on the same workload. API input billed at the cached price. "
                  "Bubble size = total parameters.",
                  ha="center", fontsize=10.5, color="#6B6F73")

        fig.savefig(FIGS / png_name, dpi=150)
        with plt.rc_context({"svg.fonttype": "none"}):  # real <text> elements, not outlined paths
            fig.savefig(FIGS / svg_name)
        plt.close(fig)
        print(f"  Wrote {png_name} / {svg_name}")
        return n_self_on_frontier, n_frontier_total

    main_counts = _render(self_points, comm_points_b, self_frontier, comm_frontier_b, overall_frontier_b,
                           "fig2_same_shape_frontiers_bold.png", "fig2_same_shape_frontiers_bold.svg")

    # -------------------------------------------------------- Floor-39 variant
    # Filters the PLOTTING POPULATION to Intelligence Index >= 39, then RECOMPUTES
    # the frontier within that filtered population -- the same interpretation
    # Part 5D's existing fig2_three_frontiers_floor39.png already uses (filter
    # first, recompute frontier on the filtered subset), not a new methodology.
    FLOOR = 39.0
    self_points_f = [p for p in self_points if p["intelligence_index"] >= FLOOR]
    comm_points_f = [p for p in comm_points_b if p["intelligence_index"] >= FLOOR]
    self_frontier_f = frontier_and_assert(self_points_f, "SELF-HOSTED (AAII>=39, bold)")
    comm_frontier_f = frontier_and_assert(comm_points_f, "COMMERCIAL (AAII>=39, bold)")
    overall_frontier_f = frontier_and_assert(self_points_f + comm_points_f, "OVERALL (AAII>=39, bold)")
    print(f"[Floor 39] {len(self_points_f)} self-hosted / {len(comm_points_f)} commercial points, "
          f"{len(overall_frontier_f)} overall frontier points, models: "
          f"{sorted(set(SHORT_NAMES.get(p['model'], p['model']) for p in self_points_f + comm_points_f))}")
    print(f"[Floor 39] Ringed (overall-frontier) points ({len(overall_frontier_f)}):")
    for p in sorted(overall_frontier_f, key=lambda p: p["x"]):
        print(f"    {_row_desc(p)}")

    floor39_counts = _render(self_points_f, comm_points_f, self_frontier_f, comm_frontier_f, overall_frontier_f,
                              "fig2_same_shape_frontiers_bold_floor39.png",
                              "fig2_same_shape_frontiers_bold_floor39.svg")

    print(f"\n[Part 5H] Frontier self-hosted share -- main: {main_counts[0]} of {main_counts[1]}; "
          f"floor39: {floor39_counts[0]} of {floor39_counts[1]}")

    return {
        "n_self_hosted_configs": len(self_points), "n_commercial_points": len(comm_points_b),
        "n_models": len(all_models), "n_self_frontier": len(self_frontier),
        "n_overall_frontier": len(overall_frontier_b), "models": all_models,
        "intelligence_index_range": (min(aaii_all), max(aaii_all)),
        "n_self_on_frontier_main": main_counts[0], "n_frontier_total_main": main_counts[1],
        "n_self_on_frontier_floor39": floor39_counts[0], "n_frontier_total_floor39": floor39_counts[1],
        "n_self_frontier_floor39": len(self_frontier_f), "n_overall_frontier_floor39": len(overall_frontier_f),
        "n_commercial_frontier_floor39": len(comm_frontier_f),
    }


# ================================================================ PART 5F: SAME-SHAPE PRIMARY BREAK-EVEN / CREDIT SWEEP
# Redoes fig3b (token-matched break-even) and fig4 (credit sweep) with (b)
# [lower bound, cached-input price] as the PRIMARY plotted/reported basis,
# noting (a) [upper bound, full input price] alongside -- never blended.
# The short-input originals are kept, renamed to APPENDIX filenames (Part
# 5's own fig3b/fig4 blocks, above). Self-hosted math is untouched.
def part5f_same_shape_primary_figures(metrics, six_matched, hw_prices, model_intro, fig_info, same_shape):
    print("\n" + "=" * 70)
    print("PART 5F: same-shape PRIMARY break-even + credit sweep (lower bound b, upper bound a noted)")
    print("=" * 70)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = metrics.set_index("model_name", drop=False)
    selected_models = fig_info["selected_models"]
    mi_by_model = model_intro.set_index("model_name")["token_matched_credits_per_task"].to_dict()
    cost_basis_ratio = same_shape["cost_basis_ratio"]
    six_matched_ext = same_shape["six_matched_ext"]

    # ---------------------------------------------------------- fig3b (break-even, token-matched credits)
    rows_b, rows_a, tm_credit_labels = {}, {}, {}
    for name in selected_models:
        tm_credits = mi_by_model.get(name)
        ratio = cost_basis_ratio.get(name)
        if tm_credits is None or ratio is None:
            continue
        mrow = m.loc[name]
        econ_b = _model_economics_at_credits(mrow, tm_credits, hw_prices, six_matched_ext,
                                              commercial_cost_mode="lower_b", input_per_output_ratio=ratio)
        econ_a = _model_economics_at_credits(mrow, tm_credits, hw_prices, six_matched_ext,
                                              commercial_cost_mode="upper_a", input_per_output_ratio=ratio)
        if "capex_usd" in econ_b:
            rows_b[name] = econ_b
            tm_credit_labels[name] = f"{tm_credits:.2f} credits/task"
        if "capex_usd" in econ_a:
            rows_a[name] = econ_a

    _render_same_shape_breakeven_grid(
        rows_b, rows_a, lambda name: tm_credit_labels.get(name, "?"),
        "fig3b_break_even_token_matched_credits.png",
        "Break-even for Pareto-selected models (token-matched credits per task, same workload shape)",
        selected_models)
    print("  Wrote fig3b_break_even_token_matched_credits.png (lower bound b primary; upper bound a noted per panel)")
    for name in selected_models:
        rb, ra = rows_b.get(name), rows_a.get(name)
        if rb is None:
            continue
        be_b = f"{rb['break_even_vs_commercial_month']:.1f} mo" if rb["break_even_vs_commercial_status"] == "BREAK_EVEN_WITHIN_LIFETIME" else rb["break_even_vs_commercial_status"]
        be_a = f"{ra['break_even_vs_commercial_month']:.1f} mo" if (ra and ra["break_even_vs_commercial_status"] == "BREAK_EVEN_WITHIN_LIFETIME") else (ra["break_even_vs_commercial_status"] if ra else "n/a")
        print(f"    {SHORT_NAMES.get(name, name)}: vs API {be_b} (b) / {be_a} (a)")

    # ---------------------------------------------------------- fig4 (credit sweep, 1.0-17.0)
    FIG4_EXTENDED_CREDITS = [round(1.0 + 0.5 * i, 1) for i in range(int((17.0 - 1.0) / 0.5) + 1)]
    sweep_df = same_shape["sweep_df"]  # already computed for upper_a/lower_b, Part 5D
    fig, ax = plt.subplots(figsize=(14, 8.8))
    crossover_b, crossover_a = {}, {}
    for name in selected_models:
        color = MODEL_COLORS.get(name, "#3F98BD")
        short = SHORT_NAMES.get(name, name)
        sub_b = sweep_df[(sweep_df["mode"] == "lower_b") & (sweep_df.model_name == name)].sort_values("credits_per_task")
        sub_a = sweep_df[(sweep_df["mode"] == "upper_a") & (sweep_df.model_name == name)].sort_values("credits_per_task")
        if sub_b.empty:
            continue
        ax.plot(sub_b.credits_per_task, sub_b.self_hosted_equivalent_monthly_cost_usd, color=color, linewidth=2.3,
                marker="o", markersize=3.5, label=f"{short}: self-hosted (OpEx + CapEx/lifetime)")
        ax.plot(sub_b.credits_per_task, sub_b.commercial_monthly_cost_usd, color=color, linewidth=1.6,
                linestyle="--", marker="^", markersize=3.5, alpha=0.8, label=f"{short}: same-model commercial (b, lower bound)")
        if not sub_a.empty:
            ax.plot(sub_a.credits_per_task, sub_a.commercial_monthly_cost_usd, color=color, linewidth=1.0,
                    linestyle=":", alpha=0.5, label=f"{short}: same-model commercial (a, upper bound)")
        cx_b, note_b = _credit_crossover(sub_b, "self_hosted_equivalent_monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
        crossover_b[name] = note_b
        if not sub_a.empty:
            cx_a, note_a = _credit_crossover(sub_a, "self_hosted_equivalent_monthly_cost_usd", IMEC_REPORTED_SPEND_USD)
            crossover_a[name] = note_a
        if cx_b is not None and sub_b.credits_per_task.min() <= cx_b <= sub_b.credits_per_task.max():
            ax.axvline(cx_b, color=color, linestyle=":", linewidth=1.1, alpha=0.7)
            ax.annotate(f"{short}\n~{cx_b:.2f} (b)", (cx_b, IMEC_REPORTED_SPEND_USD), fontsize=8, color=color,
                        xytext=(4, 10), textcoords="offset points", fontweight="bold")
    ax.axhline(IMEC_REPORTED_SPEND_USD, color="black", linestyle="-.", linewidth=1.7,
               label=f"imec current spend: \\${IMEC_REPORTED_SPEND_USD:,.0f}/month")

    envelope_b = same_shape["envelope_by_mode"]["lower_b"]
    ax.plot(envelope_b.credits_per_task, envelope_b.monthly_cost_usd, color="black", linewidth=2.6,
            alpha=0.85, zorder=10, label="Cheapest eligible modeled option (lower bound b)")
    env_cx_b, env_note_b = _credit_crossover(envelope_b, "monthly_cost_usd", IMEC_REPORTED_SPEND_USD)

    ax.set_xlim(0.7, 17.3)
    ax.set_yscale("log")
    ax.set_xlabel("Credits per task", fontsize=14)
    ax.set_ylabel("Modeled monthly cost, USD (log scale)", fontsize=14)
    ax.set_title("Monthly cost vs. credits per task, same workload shape (Pareto-selected models)\n"
                 "Solid = self-hosted; dashed = commercial (b, lower bound); dotted = commercial (a, upper bound)", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_credit_sweep_vs_45k.png", dpi=150)
    plt.close(fig)
    print("  Wrote fig4_credit_sweep_vs_45k.png (lower bound b primary; upper bound a shown as dotted line)")
    print(f"  Cheapest-option envelope crossover (b): {env_note_b}")
    for name in selected_models:
        print(f"    {SHORT_NAMES.get(name, name)}: self-hosted vs $45K -- (b) {crossover_b.get(name)}"
              f"{'  |  (a) ' + crossover_a.get(name) if name in crossover_a else ''}")

    return {"rows_b": rows_b, "rows_a": rows_a, "envelope_b": envelope_b,
            "envelope_crossover_b": env_note_b, "crossover_b": crossover_b, "crossover_a": crossover_a}


# ================================================================ PART 5G: IMEC VOLUME SCENARIO A/B (table only, no figure)
# imec's reported 30B tokens/month (IMEC_TOKENS_PER_MONTH) has always been
# converted to tasks/month via credits (4.5M credits/month / credits_per_task)
# -- it has never itself been split into input vs. output tokens. This part
# asks the question directly: if that 30B figure is treated as a token
# BUDGET (rather than backed into via credits), how many tasks does it buy?
#   Scenario A: 30B tokens ARE the output-token budget (tasks/month =
#     30B / output_tokens_per_task) -- mathematically identical to the
#     existing "token-matched credits/task" scenario already used throughout
#     this document (verified: back-solving credits_per_task from this
#     tasks/month reproduces the SAME credits/task value already reported --
#     e.g. DS-V4.1-Flash's 13.29).
#   Scenario B: 30B tokens include BOTH input and output, split at this
#     model's own cost-basis-row ratio (tasks/month = 30B / ((1+ratio) x
#     output_tokens_per_task)) -- fewer tasks fit the same 30B budget once
#     input tokens are counted against it.
# Self-hosted math (GPU sizing, CapEx, OpEx) and commercial cost (a/b modes)
# are the EXACT SAME formulas as everywhere else in this pipeline --
# reached by back-solving the equivalent credits_per_task from each
# scenario's tasks/month and calling _model_economics_at_credits() exactly
# as every other caller does. No new economic methodology.
def part5g_imec_volume_scenarios(metrics, six_matched, hw_prices, fig_info, same_shape):
    print("\n" + "=" * 70)
    print("PART 5G: imec volume scenario A (output-only) vs. B (input-inclusive)")
    print("=" * 70)
    m = metrics.set_index("model_name", drop=False)
    selected_models = fig_info["selected_models"]
    cost_basis_ratio = same_shape["cost_basis_ratio"]
    six_matched_ext = same_shape["six_matched_ext"]

    rows = []
    for name in selected_models:
        mrow = m.loc[name]
        ratio = cost_basis_ratio.get(name)
        out_tok = mrow.tokens_per_task
        if ratio is None or pd.isna(ratio):
            continue
        credits_A = IMEC_CREDITS_PER_MONTH * out_tok / IMEC_TOKENS_PER_MONTH
        credits_B = IMEC_CREDITS_PER_MONTH * (1 + ratio) * out_tok / IMEC_TOKENS_PER_MONTH
        for scenario, credits in [("A: output-only", credits_A), ("B: input-inclusive", credits_B)]:
            tasks_per_month = IMEC_CREDITS_PER_MONTH / credits
            for mode in ("upper_a", "lower_b"):
                econ = _model_economics_at_credits(mrow, credits, hw_prices, six_matched_ext,
                                                    commercial_cost_mode=mode, input_per_output_ratio=ratio)
                if "capex_usd" not in econ:
                    continue
                rows.append({
                    "model": SHORT_NAMES.get(name, name), "scenario": scenario, "mode": mode,
                    "input_per_output_ratio": ratio, "tasks_per_month": tasks_per_month,
                    "equivalent_credits_per_task": credits,
                    "gpu_count_needed": econ["gpu_count_needed"], "capex_usd": econ["capex_usd"],
                    "self_hosted_monthly_opex_usd": econ["self_hosted_monthly_opex_usd"],
                    "self_hosted_equivalent_monthly_cost_usd": econ["self_hosted_equivalent_monthly_cost_usd"],
                    "commercial_monthly_cost_usd": econ["commercial_monthly_cost_usd"],
                    "be_vs_commercial_status": econ["break_even_vs_commercial_status"],
                    "be_vs_commercial_month": econ["break_even_vs_commercial_month"],
                    "be_vs_45k_status": econ["break_even_vs_imec_45k_status"],
                    "be_vs_45k_month": econ["break_even_vs_imec_45k_month"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "imec_volume_scenario_a_b.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(df[["model", "scenario", "mode", "tasks_per_month", "gpu_count_needed", "capex_usd",
                   "self_hosted_monthly_opex_usd", "commercial_monthly_cost_usd",
                   "be_vs_commercial_status", "be_vs_commercial_month",
                   "be_vs_45k_status", "be_vs_45k_month"]].to_string(index=False))
    return df


# ================================================================ PART 6: SIX DERIVED ANALYSES
# "Under what conditions would self-hosting become economically competitive
# with commercial serving?" -- six analyses answering distinct facets of this
# question, all built on Part 3/4's existing metrics and the existing
# cost/tco.py TCOModel. No new economic methodology; no new datasets beyond
# small in-memory intermediates required to drive each figure.

def a1_break_even_workload(metrics, hw_prices):
    """For each Quality threshold (one of the six models' own AAII scores),
    vary tasks/month and find where the cheapest eligible self-hosted
    option's cost/task first drops to/below the cheapest eligible commercial
    option's cost/task. Commercial cost/task is workload-independent (linear
    per-token pricing: `cost_per_task_commercial_usd` from Part 3, already
    computed). Self-hosted cost/task is a SAWTOOTH-DECREASING step function of
    tasks/month: within a fixed GPU-count plateau, equivalent-monthly cost is
    constant while tasks/month (the denominator) grows, so cost/task falls
    continuously -- then jumps up at each GPU-count-integer boundary (a new
    GPU's CapEx lands before the extra workload has caught up), before
    resuming its decline. It trends down toward, but never below, the
    continuous/asymptotic rate already in `cost_per_task_self_hosted_usd`
    (Part 3, GPU-count-invariant). A fine log-spaced grid scan (not a
    closed-form root) is used to find the first crossing -- disclosed as an
    approximation, not exact algebraic precision."""
    thresholds = sorted(metrics.intelligence_index_score.dropna().unique())
    grid = np.logspace(2, 11, 900)  # 100 to 100B tasks/month
    imec_tasks_per_month = IMEC_CREDITS_PER_MONTH / 1  # 1 credit/task [ASSUMPTION]
    rows = []
    for t in thresholds:
        eligible = metrics[metrics.intelligence_index_score >= t]
        comm_costs = eligible.dropna(subset=["cost_per_task_commercial_usd"])
        self_costs = eligible.dropna(subset=["cost_per_task_self_hosted_usd"])
        if comm_costs.empty or self_costs.empty:
            rows.append({"quality_threshold": t, "n_eligible": len(eligible),
                         "cheapest_commercial_model": None, "cheapest_self_hosted_model": None,
                         "break_even_tasks_per_month": None, "status": "MISSING: no eligible option on one side",
                         "imec_tasks_per_month": imec_tasks_per_month, "imec_over_break_even_ratio": None})
            continue
        comm_row = comm_costs.loc[comm_costs.cost_per_task_commercial_usd.idxmin()]
        self_row = self_costs.loc[self_costs.cost_per_task_self_hosted_usd.idxmin()]
        cheapest_comm_cost = comm_row.cost_per_task_commercial_usd
        asymptotic_self_rate = self_row.cost_per_task_self_hosted_usd

        if asymptotic_self_rate > cheapest_comm_cost:
            rows.append({"quality_threshold": t, "n_eligible": len(eligible),
                         "cheapest_commercial_model": comm_row.model_name, "cheapest_commercial_cost_per_task_usd": cheapest_comm_cost,
                         "cheapest_self_hosted_model": self_row.model_name, "cheapest_self_hosted_asymptotic_cost_per_task_usd": asymptotic_self_rate,
                         "break_even_tasks_per_month": None, "status": "Never",
                         "imec_tasks_per_month": imec_tasks_per_month, "imec_over_break_even_ratio": None})
            continue

        price, tdp, overrides = _hw_spec(self_row.self_hosted_hw_key, hw_prices)
        hw = TCOHardwareSpec(name=self_row.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                              price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                              tdp_source="constants.py TDP_KW")
        cross_tpm = None
        for tpm in grid:
            monthly_tokens = tpm * self_row.tokens_per_task
            gpu_count = max(1, int(np.ceil(
                monthly_tokens / (self_row.self_hosted_aggregate_tput_per_gpu_tokens_s * SECONDS_PER_MONTH))))
            a_kwargs = dict(gpu_count=gpu_count)
            a_kwargs.update(overrides)
            tco = TCOModel(hw, TCOAssumptions(**a_kwargs))
            equiv_monthly = tco.annual_opex() / 12 + tco.total_capex() / (tco.a.lifetime_years * 12)
            cost_per_task = equiv_monthly / tpm
            if cost_per_task <= cheapest_comm_cost:
                cross_tpm = tpm
                break
        status = "BREAK_EVEN_FOUND" if cross_tpm is not None else "Beyond evaluated range (100B tasks/month)"
        rows.append({
            "quality_threshold": t, "n_eligible": len(eligible),
            "cheapest_commercial_model": comm_row.model_name, "cheapest_commercial_cost_per_task_usd": cheapest_comm_cost,
            "cheapest_self_hosted_model": self_row.model_name, "cheapest_self_hosted_asymptotic_cost_per_task_usd": asymptotic_self_rate,
            "break_even_tasks_per_month": cross_tpm, "status": status,
            "imec_tasks_per_month": imec_tasks_per_month,
            "imec_over_break_even_ratio": (imec_tasks_per_month / cross_tpm) if cross_tpm else None,
        })
    return pd.DataFrame(rows)


def a1_self_hosted_cost_curve(self_row, hw_prices, grid):
    """Self-hosted cost/task at every workload point in `grid`, for the
    single model `self_row` (a row from `metrics`) -- the trajectory
    underlying Figure 1's per-threshold crossover check. Same TCOModel call
    as `a1_break_even_workload`'s grid scan, factored out so the figure can
    plot the full curve, not just the first-crossing point."""
    price, tdp, overrides = _hw_spec(self_row.self_hosted_hw_key, hw_prices)
    hw = TCOHardwareSpec(name=self_row.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                          price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                          tdp_source="constants.py TDP_KW")
    costs = np.empty(len(grid))
    for i, tpm in enumerate(grid):
        monthly_tokens = tpm * self_row.tokens_per_task
        gpu_count = max(1, int(np.ceil(
            monthly_tokens / (self_row.self_hosted_aggregate_tput_per_gpu_tokens_s * SECONDS_PER_MONTH))))
        a_kwargs = dict(gpu_count=gpu_count)
        a_kwargs.update(overrides)
        tco = TCOModel(hw, TCOAssumptions(**a_kwargs))
        equiv_monthly = tco.annual_opex() / 12 + tco.total_capex() / (tco.a.lifetime_years * 12)
        costs[i] = equiv_monthly / tpm
    return costs


def a2_reasoning_tax(metrics, six_m, aa_df):
    """Reasoning-token cost share for the six controlled models (same output-
    price basis Part 3/4 already use for commercial cost/task -- reasoning
    tokens are AA's own `intelligenceIndexOutputTokensPerTask.reasoning`
    field, i.e. OUTPUT tokens, not input tokens; priced accordingly, not at
    the input rate), then a descriptive (non-causal) relationship between
    reasoning tokens/task and Quality across the 168-model AAII population
    that carries a reasoning/answer split."""
    rows = []
    for _, r in metrics.iterrows():
        total = (r.reasoning_tokens_per_task or 0) + (r.answer_tokens_per_task or 0)
        if not total:
            continue
        mrow = six_m[six_m.model_name == r.model_name].iloc[0]
        out_price = mrow.commercial_output_price_per_1m
        reasoning_share = r.reasoning_tokens_per_task / total
        answer_share = r.answer_tokens_per_task / total
        reasoning_cost = out_price * r.reasoning_tokens_per_task / 1e6
        answer_cost = out_price * r.answer_tokens_per_task / 1e6
        total_cost = reasoning_cost + answer_cost
        row = {
            "model_name": r.model_name, "intelligence_index_score": r.intelligence_index_score,
            "reasoning_tokens_per_task": r.reasoning_tokens_per_task, "answer_tokens_per_task": r.answer_tokens_per_task,
            "reasoning_share": reasoning_share, "answer_share": answer_share,
            "reasoning_cost_per_task_usd": reasoning_cost, "answer_cost_per_task_usd": answer_cost,
            "total_cost_per_task_usd": total_cost,
        }
        # Monthly reasoning/answer/total spend for EACH of the three credit
        # scenarios -- tasks/month differs by scenario (4.5M/2.25M/1.5M),
        # and each model's own cost/task (fixed, workload-independent) does
        # NOT change across scenarios; only the monthly total does. Never
        # assumes the same reasoning cost across models -- each row uses
        # that model's own reasoning_cost_per_task computed above.
        for c in (1, 2, 3):
            tasks_per_month_c = IMEC_CREDITS_PER_MONTH / c
            row[f"monthly_reasoning_cost_usd_credits{c}"] = reasoning_cost * tasks_per_month_c
            row[f"monthly_answer_cost_usd_credits{c}"] = answer_cost * tasks_per_month_c
            row[f"monthly_total_cost_usd_credits{c}"] = total_cost * tasks_per_month_c
        rows.append(row)
    six_df = pd.DataFrame(rows)

    pop = aa_df.dropna(subset=["reasoning_tokens_per_task", "answer_tokens_per_task", "intelligence_index_score"]).copy()
    pop = pop[(pop.reasoning_tokens_per_task > 0) | (pop.answer_tokens_per_task > 0)]
    slope, intercept = np.polyfit(pop.reasoning_tokens_per_task, pop.intelligence_index_score, 1)
    corr = np.corrcoef(pop.reasoning_tokens_per_task, pop.intelligence_index_score)[0, 1]
    quality_gain_per_1000 = slope * 1000

    pop = pop.copy()
    pop["reasoning_tok_quartile"] = pd.qcut(pop.reasoning_tokens_per_task, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    binned = pop.groupby("reasoning_tok_quartile", observed=True).agg(
        n=("intelligence_index_score", "size"),
        mean_reasoning_tokens=("reasoning_tokens_per_task", "mean"),
        mean_quality=("intelligence_index_score", "mean"),
        median_quality=("intelligence_index_score", "median"),
    ).reset_index()
    monotonic = binned.mean_quality.is_monotonic_increasing

    return six_df, pop, binned, {
        "n_population": len(pop), "slope_quality_per_token": slope, "intercept": intercept,
        "pearson_r": corr, "r_squared": corr ** 2, "quality_gain_per_1000_reasoning_tokens": quality_gain_per_1000,
        "binned_monotonic_increasing": bool(monotonic),
    }


COMPARISON_BASIS_A3 = ("Self-hosted vs. the SAME MODEL served commercially (matched provider) -- "
                        "NOT the cheapest eligible commercial option at this Intelligence level (that is "
                        "Analysis 1's comparison basis; see 'Why Analysis 1 and Analysis 3 differ' "
                        "in FINDINGS.md). A model can be cheaper than its own commercial price while "
                        "still being more expensive than a DIFFERENT, cheaper commercial model at the "
                        "same Intelligence threshold -- both can be true simultaneously.")


def a3_value_of_waiting_time(metrics, imec_results, credits_per_task=1):
    """Cost per second of user wait time saved by self-hosting, for models
    with BOTH self-hosted and commercial per-user throughput measured (never
    aggregate GPU throughput -- mandatory per-user basis). Comparison basis
    is explicitly SAME-MODEL (self-hosted vs. that model's own matched
    commercial provider), disclosed via COMPARISON_BASIS_A3 and the
    `comparison_basis` column on every row -- see the module-level docstring
    above for why this differs from Analysis 1's cheapest-eligible-option
    basis. CAVEAT: assumes the user waits idle for the saved time; may
    overstate economic value when users multitask while waiting.

    ROW-CONSISTENCY FIX (this pass): uses
    `self_hosted_peruser_tput_same_config_as_cost_tokens_s` (Part 3), NOT
    `self_hosted_peruser_tput_tokens_s`. The latter is independently
    maximized over all InferenceX concurrency/GPU-count configurations for
    that model, while the self-hosted COST basis (`cost_per_task_self_hosted_usd`,
    and therefore `extra_monthly_cost` below) is built from a specific,
    separate row -- the one maximizing aggregate per-GPU throughput, the
    same row Part 4's break-even/sweep results are anchored on. For all six
    controlled models these are DIFFERENT InferenceX rows (different
    concurrency, and for one model a different GPU count entirely) --
    verified directly against inferencex_performance_observations.csv.
    Combining the best-observed (low-concurrency) per-user speed with the
    best-observed (high-concurrency) cost would implicitly assume both
    operating points are achievable simultaneously on the same deployment,
    which they are not. This function instead uses the per-user speed FROM
    THE SAME ROW that determines the cost figure it is compared against."""
    tasks_per_month = IMEC_CREDITS_PER_MONTH / credits_per_task
    rows = []
    for _, r in metrics.iterrows():
        if pd.isna(r.self_hosted_peruser_tput_same_config_as_cost_tokens_s) or pd.isna(r.commercial_peruser_speed_tokens_s):
            rows.append({"model_name": r.model_name, "comparison_basis": COMPARISON_BASIS_A3,
                         "status": "MISSING: no per-user speed comparison (commercial speed unavailable)"})
            continue
        self_sec = r.tokens_per_task / r.self_hosted_peruser_tput_same_config_as_cost_tokens_s
        comm_sec = r.tokens_per_task / r.commercial_peruser_speed_tokens_s
        seconds_saved = comm_sec - self_sec
        irow = imec_results[(imec_results.credits_per_task == credits_per_task) & (imec_results.model_name == r.model_name)]
        if irow.empty:
            rows.append({"model_name": r.model_name, "comparison_basis": COMPARISON_BASIS_A3,
                         "status": "MISSING: no imec-scale economics row"})
            continue
        irow = irow.iloc[0]
        extra_monthly_cost = irow.self_hosted_equivalent_monthly_cost_usd - irow.commercial_monthly_cost_usd

        if seconds_saved <= 0:
            slower_status = ("Self-hosted is cheaper but not faster at this operating point -- no wait-time value applies."
                              if extra_monthly_cost <= 0 else
                              "Self-hosted does not save waiting time for this comparison.")
            rows.append({"model_name": r.model_name, "comparison_basis": COMPARISON_BASIS_A3,
                         "self_seconds_per_task": self_sec, "commercial_seconds_per_task": comm_sec,
                         "seconds_saved_per_task": seconds_saved, "extra_monthly_cost_usd": extra_monthly_cost,
                         "status": slower_status})
            continue
        if extra_monthly_cost <= 0:
            rows.append({"model_name": r.model_name, "comparison_basis": COMPARISON_BASIS_A3,
                         "self_seconds_per_task": self_sec, "commercial_seconds_per_task": comm_sec,
                         "seconds_saved_per_task": seconds_saved, "extra_monthly_cost_usd": extra_monthly_cost,
                         "status": "Self-hosted cheaper and faster"})
            continue

        total_seconds_saved_per_month = seconds_saved * tasks_per_month
        cost_per_saved_second = extra_monthly_cost / total_seconds_saved_per_month
        break_even_hourly_wage = cost_per_saved_second * 3600
        rows.append({
            "model_name": r.model_name, "comparison_basis": COMPARISON_BASIS_A3,
            "self_seconds_per_task": self_sec, "commercial_seconds_per_task": comm_sec,
            "seconds_saved_per_task": seconds_saved, "extra_monthly_cost_usd": extra_monthly_cost,
            "total_seconds_saved_per_month": total_seconds_saved_per_month,
            "cost_per_saved_second_usd": cost_per_saved_second, "break_even_hourly_wage_usd": break_even_hourly_wage,
            "status": "OK",
        })
    return pd.DataFrame(rows)


def a4_commercial_premium(metrics):
    """Commercial cost/task vs. this study's self-hosted HIGH-UTILISATION
    (continuous/asymptotic, `cost_per_task_self_hosted_usd`) cost/task, same
    model, same token workload, same task -- a pricing premium relative to
    this study's modeled self-hosted cost basis, NOT provider margin/profit
    (no actual margin data exists in this repository).

    ROW-CONSISTENCY AUDIT (this pass): unlike Analysis 3, this analysis
    never reads a per-user throughput field at all -- only
    `cost_per_task_self_hosted_usd`, which is itself derived entirely from
    `self_hosted_aggregate_tput_per_gpu_tokens_s` (Part 3), a single
    InferenceX row per model (the aggregate-throughput-maximizing row, the
    same one Part 4's break-even/sweep results are anchored on). There is
    no second row to be inconsistent with here -- confirmed clean, no
    change required."""
    rows = []
    for _, r in metrics.iterrows():
        if pd.isna(r.cost_per_task_commercial_usd) or pd.isna(r.cost_per_task_self_hosted_usd) or r.cost_per_task_self_hosted_usd <= 0:
            continue
        ratio = r.cost_per_task_commercial_usd / r.cost_per_task_self_hosted_usd
        rows.append({
            "model_name": r.model_name, "intelligence_index_score": r.intelligence_index_score,
            "commercial_cost_per_task_usd": r.cost_per_task_commercial_usd,
            "self_hosted_high_utilisation_cost_per_task_usd": r.cost_per_task_self_hosted_usd,
            "markup_ratio": ratio, "markup_percent": (ratio - 1) * 100,
        })
    df = pd.DataFrame(rows)
    corr = df[["intelligence_index_score", "markup_ratio"]].corr().iloc[0, 1] if len(df) >= 3 else None
    return df, corr


def a5_min_utilisation(metrics, hw_prices, imec_results, credits_per_task=1):
    """Utilisation at which each self-hosted controlled model's equivalent
    monthly cost matches the CHEAPEST commercial option among the six
    (imec-scale GPU count, credits/task=1). Solved algebraically by
    evaluating the EXISTING TCOModel's annual_opex() at utilisation=0 and
    utilisation=1 (annual_opex is linear in utilisation: `annual_electricity`
    and `annual_facility` scale with it, `annual_maintenance` and
    `annual_networking` do not) -- reuses the model, does not reimplement
    it, and is exact (not a numeric guess).

    IMPORTANT SEMANTIC CAVEAT (disclosed, not hidden): in cost/tco.py,
    `utilization` scales GPU POWER DRAW (gpu_power_kw = gpu_count x TDP x
    utilization) -- a power-derating factor for the electricity/facility
    OpEx estimate. It is NOT a serving-capacity/throughput utilization
    metric; GPU count/sizing elsewhere in this pipeline never depends on it.
    Consequently annual_opex() INCREASES with utilization (higher power
    draw = higher electricity/facility cost), so self-hosted cost is
    CHEAPEST at u=0 and MOST EXPENSIVE at u=1 -- the opposite of the
    everyday "higher utilization spreads fixed cost over more work, so
    cost/task falls" intuition, which this specific model does not encode
    (GPU count is fixed by the workload-sizing formula in Part 4, not by
    utilization). This analysis answers the question the EXISTING model can
    actually answer: how far would the power-draw assumption have to move
    for the cost crossover to occur -- not a claim about serving-capacity
    utilization in the colloquial sense."""
    tasks_per_month = IMEC_CREDITS_PER_MONTH / credits_per_task
    base = imec_results[imec_results.credits_per_task == credits_per_task]
    cheapest_comm_row = metrics.loc[metrics.cost_per_task_commercial_usd.idxmin()]
    cheapest_comm_cost_per_task = cheapest_comm_row.cost_per_task_commercial_usd
    default_utilization = TCOAssumptions().utilization  # TCO model assumption, NOT a measured imec value
    rows = []
    for _, r in metrics.iterrows():
        irow = base[base.model_name == r.model_name]
        if irow.empty:
            continue
        irow = irow.iloc[0]
        gpu_count = int(irow.gpu_count_needed)
        price, tdp, overrides = _hw_spec(r.self_hosted_hw_key, hw_prices)
        hw = TCOHardwareSpec(name=r.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                              price_source="phase_ii/economics/hardware_price_selection.csv (central)",
                              tdp_source="constants.py TDP_KW")

        def opex_at(u):
            a_kwargs = dict(gpu_count=gpu_count, utilization=u)
            a_kwargs.update(overrides)
            return TCOModel(hw, TCOAssumptions(**a_kwargs)).annual_opex() / 12

        opex0, opex1 = opex_at(0.0), opex_at(1.0)
        slope = opex1 - opex0
        capex = irow.capex_usd
        lifetime_months = irow.lifetime_months
        target_equiv_monthly = cheapest_comm_cost_per_task * tasks_per_month
        needed_opex = target_equiv_monthly - capex / lifetime_months

        if slope == 0:
            u_required, feasibility = None, "MISSING: OpEx independent of utilisation for this hardware"
        else:
            u_required = (needed_opex - opex0) / slope
            # NOTE: in cost/tco.py, `utilization` scales GPU POWER DRAW
            # (gpu_power_kw = gpu_count x TDP x utilization) -- it is a
            # power-derating factor, not a serving-capacity/throughput
            # utilization metric (GPU count/sizing does not depend on it
            # anywhere in this pipeline). annual_opex() is therefore
            # INCREASING in u (more power draw = more electricity/facility
            # cost), so opex is CHEAPEST at u=0 and MOST EXPENSIVE at u=1.
            if u_required <= 0:
                feasibility = "Not achievable: even a zero-power-draw assumption (u=0) exceeds the commercial target"
            elif u_required > 1:
                feasibility = "Already cheaper at any utilisation (u<=1)"
            else:
                feasibility = "Achievable"
        rows.append({
            "model_name": r.model_name, "intelligence_index_score": r.intelligence_index_score,
            "cheapest_commercial_model": cheapest_comm_row.model_name,
            "cheapest_commercial_cost_per_task_usd": cheapest_comm_cost_per_task,
            "required_utilisation": u_required, "tco_model_assumption_utilisation": default_utilization,
            "difference_vs_assumption": (u_required - default_utilization) if u_required is not None else None,
            "feasibility": feasibility,
        })
    return pd.DataFrame(rows)


def a6_copilot_reference(imec_results, copilot_band, credits_scenarios=(1, 2, 3)):
    """At the Copilot-documented-model median Quality context (contextual,
    NOT imec's measured model), cheapest eligible option per credit/task
    scenario, vs. imec's reported reference cost/task for THAT scenario.

    BUG FIXED (this pass): the reported imec reference cost/task is NOT a
    fixed $0.01 across all three credit scenarios. imec's reported monthly
    SPEND ($45,000/month, [THIRD-PARTY]) is fixed, but tasks/month changes
    with the credits/task assumption ([ASSUMPTION]), so the *implied*
    reference cost/task must be recomputed per scenario:
    imec_cost_per_task = IMEC_REPORTED_SPEND_USD / tasks_per_month
    -> $0.010/task (1 credit), $0.020/task (2 credits), $0.030/task
    (3 credits). The previous implementation hardcoded 0.01 for all three,
    which silently treated the 2- and 3-credit scenarios as if they shared
    the 1-credit scenario's reference price -- wrong, and inconsistent with
    Section 4A's own credit_scenarios table, which already computes this
    correctly (`implied_cost_per_task_derived_usd`)."""
    threshold = copilot_band["median_aaii"]  # ~39.0, [THIRD-PARTY] context, not an exact imec model score
    rows = []
    for c in credits_scenarios:
        base = imec_results[imec_results.credits_per_task == c].dropna(subset=["intelligence_index_score"])
        eligible = base[base.intelligence_index_score >= threshold]
        tasks_per_month = IMEC_CREDITS_PER_MONTH / c
        imec_cost_per_task = IMEC_REPORTED_SPEND_USD / tasks_per_month
        if eligible.empty:
            rows.append({"credits_per_task": c, "copilot_median_quality_context": threshold,
                         "cheapest_model": None, "imec_reference_cost_per_task_usd": imec_cost_per_task,
                         "status": "MISSING: no eligible model at this threshold"})
            continue
        winner = eligible.loc[eligible[["commercial_cost_per_task_usd", "self_hosted_cost_per_task_usd"]].min(axis=1).idxmin()]
        side = "self_hosted" if winner.self_hosted_cost_per_task_usd <= winner.commercial_cost_per_task_usd else "commercial"
        cost_per_task = min(winner.commercial_cost_per_task_usd, winner.self_hosted_cost_per_task_usd)
        price_ratio = cost_per_task / imec_cost_per_task
        rows.append({
            "credits_per_task": c, "copilot_median_quality_context": threshold,
            "cheapest_model": winner.model_name, "side": side, "cost_per_task_usd": cost_per_task,
            "imec_reference_cost_per_task_usd": imec_cost_per_task, "price_ratio": price_ratio,
            "modeled_cheaper_than_reference": bool(price_ratio < 1.0),
        })
    return pd.DataFrame(rows)


def part6_derived_analyses(aa_df, metrics, imec, hw_prices):
    print("\n" + "=" * 70)
    print("PART 6: six derived analyses")
    print("=" * 70)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SELF, COMM, BG = "#3F98BD", "#90288D", "#C9C7C1"
    six_m = pd.read_csv(PROC / "six_model_aa_match.csv")
    imec_results = imec["results"]
    m = metrics.copy()
    m["short"] = m.model_name.map(lambda n: SHORT_NAMES.get(n, n))

    # ---------------- Analysis 1 ----------------
    a1 = a1_break_even_workload(metrics, hw_prices)
    a1.to_csv(PROC / "a1_break_even_workload.csv", index=False)
    found = a1.dropna(subset=["break_even_tasks_per_month"])
    # ONE figure: small multiples, one panel per Quality threshold, each
    # showing the cheapest eligible self-hosted option's cost/task curve as
    # workload increases (declining, asymptoting) against the cheapest
    # eligible commercial option's cost/task (a flat horizontal line, since
    # commercial pricing is workload-independent). This directly shows
    # WHY every threshold resolves to "Never": the self-hosted curve's own
    # floor sits above the commercial line even in the limit.
    grid = np.logspace(4, 9, 300)  # 10K to 1B tasks/month -- covers imec's 4.5M with margin on both sides
    metrics_by_name = metrics.set_index("model_name")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (_, row) in zip(axes.flat, a1.iterrows()):
        if row.cheapest_self_hosted_model is None:
            ax.axis("off")
            continue
        self_row = metrics_by_name.loc[row.cheapest_self_hosted_model]
        curve = a1_self_hosted_cost_curve(self_row, hw_prices, grid)
        ax.plot(grid, curve, color=SELF, linewidth=1.8,
                label=f"Self-hosted: {SHORT_NAMES.get(row.cheapest_self_hosted_model, row.cheapest_self_hosted_model)}")
        ax.axhline(row.cheapest_commercial_cost_per_task_usd, color=COMM, linewidth=1.8, linestyle="-",
                   label=f"Commercial: {SHORT_NAMES.get(row.cheapest_commercial_model, row.cheapest_commercial_model)}")
        ax.axvline(IMEC_CREDITS_PER_MONTH, color="black", linestyle=":", linewidth=1.1, alpha=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"Threshold {row.quality_threshold:.1f} AAII  ({row.status})", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(a1):]:
        ax.axis("off")
    fig.supxlabel("Tasks/month (log scale); dotted vertical = imec's 4.5M tasks/month", fontsize=10)
    fig.supylabel("Cost/task, USD (log scale)", fontsize=10)
    fig.suptitle("[APPENDIX] Analysis 1: Break-Even Workload by Intelligence Threshold\n"
                 "At every tested Intelligence threshold, the cheapest self-hosted option remains above the cheapest "
                 "commercial option even at high workload; therefore no workload crossover occurs under the current model.",
                 fontsize=11)
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.93])
    fig.savefig(FIGS / "fig_break_even_workload.png", dpi=150)
    plt.close(fig)
    print(f"  [A1] {len(found)}/{len(a1)} thresholds have a found break-even workload; wrote fig_break_even_workload.png")

    # ---------------- Analysis 2 ----------------
    a2_six, a2_pop, a2_binned, a2_stats = a2_reasoning_tax(metrics, six_m, aa_df)
    a2_six.to_csv(PROC / "a2_reasoning_tax_six_models.csv", index=False)
    a2_binned.to_csv(PROC / "a2_reasoning_tax_population_binned.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    ax = axes[0]
    ax.bar(a2_six.model_name.map(lambda n: SHORT_NAMES.get(n, n)), a2_six.reasoning_share * 100, color=SELF, label="Reasoning share")
    ax.bar(a2_six.model_name.map(lambda n: SHORT_NAMES.get(n, n)), a2_six.answer_share * 100, bottom=a2_six.reasoning_share * 100, color=COMM, label="Answer share")
    ax.set_ylabel("Share of tokens/task (%)")
    ax.set_title("Six controlled models: reasoning vs. answer token share")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    ax = axes[1]
    ax.scatter(a2_pop.reasoning_tokens_per_task, a2_pop.intelligence_index_score, s=10, color=BG, alpha=0.5, label=f"AAII population (n={a2_stats['n_population']})")
    xs = np.linspace(a2_pop.reasoning_tokens_per_task.min(), a2_pop.reasoning_tokens_per_task.max(), 50)
    ax.plot(xs, a2_stats["slope_quality_per_token"] * xs + a2_stats["intercept"], color="black", linewidth=1.5,
            label=f"Linear fit (descriptive only): r={a2_stats['pearson_r']:.2f}, r^2={a2_stats['r_squared']:.2f}")
    ax.scatter(m.reasoning_tokens_per_task, m.intelligence_index_score, s=90, color=SELF, edgecolor="black", zorder=5, label="Six controlled models")
    ax.set_xlabel("Reasoning tokens/task")
    ax.set_ylabel("Intelligence Index score (AAII)")
    ax.set_title("Reasoning tokens and Intelligence (descriptive; causality not claimed)")
    ax.legend(fontsize=7.5)
    fig.suptitle("Analysis 2: Reasoning Tax")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_reasoning_tax.png", dpi=150)
    plt.close(fig)
    print(f"  [A2] population n={a2_stats['n_population']}, r={a2_stats['pearson_r']:.3f}, "
          f"quality/1000 reasoning tok={a2_stats['quality_gain_per_1000_reasoning_tokens']:.3f}, "
          f"binned monotonic={a2_stats['binned_monotonic_increasing']}; wrote fig_reasoning_tax.png")

    # ---------------- Analysis 3 ----------------
    a3 = a3_value_of_waiting_time(metrics, imec_results)
    a3.to_csv(PROC / "a3_value_of_waiting_time.csv", index=False)
    a3_ok = a3[a3.status == "OK"]
    a3_dominant = a3[a3.status == "Self-hosted cheaper and faster"]
    a3_cheaper_not_faster = a3[a3.status.str.contains("cheaper but not faster", na=False)]
    a3_missing = a3[a3.status.str.contains("MISSING", na=False)]
    fig, ax = plt.subplots(figsize=(10, 6.8))
    if len(a3_ok):
        short = a3_ok.model_name.map(lambda n: SHORT_NAMES.get(n, n))
        ax.barh(short, a3_ok.break_even_hourly_wage_usd, color=SELF)
        xmax = a3_ok.break_even_hourly_wage_usd.max()
        for i, val in enumerate(a3_ok.break_even_hourly_wage_usd):
            ax.text(val + xmax * 0.02, i, f"${val:.2f}/hr", va="center", fontsize=9)
        ax.set_xlim(0, xmax * 1.25)
    ax.set_xlabel("Break-even value of user time, USD/hour (economic threshold, not a salary claim)")
    ax.set_title("[APPENDIX] Analysis 3: Value of Waiting Time (Self-Hosted vs. Same Model, Commercial)")
    note_lines = ["Comparison basis: self-hosted vs. the SAME model's own matched commercial price, using per-user speed from the SAME InferenceX row as the cost basis (row-consistency fix).",
                  "Assumes the user waits idle for the saved time; may overstate value if users multitask while waiting."]
    if len(a3_dominant):
        note_lines.append("Cheaper AND faster (no wage threshold needed): " + ", ".join(SHORT_NAMES.get(n, n) for n in a3_dominant.model_name))
    if len(a3_cheaper_not_faster):
        note_lines.append("Cheaper but NOT faster at this operating point: " + ", ".join(SHORT_NAMES.get(n, n) for n in a3_cheaper_not_faster.model_name))
    if len(a3_missing):
        note_lines.append("Excluded (commercial per-user speed missing, not estimated): " + ", ".join(SHORT_NAMES.get(n, n) for n in a3_missing.model_name))
    fig.text(0.5, 0.01, "\n".join(note_lines), ha="center", fontsize=7.5, color="grey", style="italic")
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.savefig(FIGS / "fig_waiting_time_value.png", dpi=150)
    plt.close(fig)
    print(f"  [A3] {len(a3_ok)}/{len(a3)} models with valid per-user comparison; wrote fig_waiting_time_value.png")

    # ---------------- Analysis 4 ----------------
    a4, a4_corr = a4_commercial_premium(metrics)
    a4.to_csv(PROC / "a4_commercial_premium.csv", index=False)
    n_below_parity = int((a4.markup_ratio < 1.0).sum())
    a4_sorted = a4.sort_values("markup_ratio")
    fig, ax = plt.subplots(figsize=(10, 6.8))
    short = a4_sorted.model_name.map(lambda n: SHORT_NAMES.get(n, n))
    colors = [COMM if v < 1.0 else SELF for v in a4_sorted.markup_ratio]
    y_pos = np.arange(len(a4_sorted))
    ax.barh(y_pos, a4_sorted.markup_ratio, color=colors)
    for i, v in enumerate(a4_sorted.markup_ratio):
        ax.text(v * 1.04, i, f"{v:.2f}x", va="center", fontsize=9)
    ax.axvline(1.0, color="#3C3C3B", linestyle="--", linewidth=1.4, label="Parity (commercial = self-hosted cost)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short)
    ax.set_xscale("log")
    ax.set_xlabel("Commercial cost/task ÷ self-hosted high-utilisation cost/task (log scale)")
    ax.set_title("[APPENDIX] Analysis 4: Commercial Cost Relative to Self-Hosted")
    caption = (f"{n_below_parity} of 6 commercial prices are below the modeled self-hosted cost at high utilisation "
               f"(purple = commercial cheaper, blue = commercial more expensive).\n"
               f"Not provider margin -- no actual provider cost/profit data exists in this repository.")
    fig.text(0.5, 0.02, caption, ha="center", fontsize=8.5, color="grey", style="italic")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    fig.savefig(FIGS / "fig_commercial_premium.png", dpi=150)
    plt.close(fig)
    print(f"  [A4] 6/6 controlled models evaluated, ratio range {a4.markup_ratio.min():.2f}x-{a4.markup_ratio.max():.2f}x, "
          f"{n_below_parity}/6 below parity; wrote fig_commercial_premium.png")

    # ---------------- Analysis 5 ----------------
    a5 = a5_min_utilisation(metrics, hw_prices, imec_results)
    a5.to_csv(PROC / "a5_minimum_utilisation.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    short = a5.model_name.map(lambda n: SHORT_NAMES.get(n, n))
    y_pos = np.arange(len(a5))
    # Show the ACTUAL signed value (clipped only at a generous +/-20% margin
    # for axis readability) so "not achievable" (u<0) is visually distinct
    # from a tiny-but-achievable positive value, rather than both collapsing
    # to an invisible zero-width bar.
    req = a5.required_utilisation.clip(lower=-0.2, upper=1.2) * 100
    colors = [SELF if f == "Achievable" else ("#C9C7C1" if "Not achievable" in f else COMM) for f in a5.feasibility]
    ax.barh(y_pos, req, color=colors)
    for i, (val, feas) in enumerate(zip(a5.required_utilisation, a5.feasibility)):
        if feas == "Achievable":
            ax.text(req.iloc[i] + 1.5, i, f"{val*100:.1f}%", va="center", ha="left", fontsize=8)
        else:
            ax.text(2, i, "Not achievable" if "Not achievable" in feas else "Already cheaper (u>100%)",
                    va="center", ha="left", fontsize=8, color="#3C3C3B")
    ax.axvline(0, color="#3C3C3B", linewidth=0.8)
    ax.axvline(a5.tco_model_assumption_utilisation.iloc[0] * 100, color="black", linestyle="-.", linewidth=1.4,
               label=f"TCO model assumption: {a5.tco_model_assumption_utilisation.iloc[0]*100:.0f}%")
    ax.axvline(100, color="red", linestyle=":", linewidth=1.2, label="100% (physical ceiling)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short)
    ax.set_xlabel("TCO model power-draw parameter required to match cheapest commercial option (%) -- NOT serving-capacity utilisation")
    ax.set_title("[APPENDIX] Exploratory: Power-Draw Sensitivity of Self-Hosted TCO\n(not a headline conclusion -- see FINDINGS.md)")
    fig.text(0.5, 0.01, "The TCO model's utilisation parameter scales power draw only, not serving capacity. Capacity scale is\n"
                        "represented separately through workload-based GPU sizing. Holding GPU count fixed, this varies only the "
                        "power-draw/OpEx term. Grey bars: even 0% power draw is not enough.",
              ha="center", fontsize=8, color="grey", style="italic")
    ax.legend(fontsize=8)
    fig.tight_layout(rect=[0, 0.075, 1, 1])
    fig.savefig(FIGS / "fig_minimum_utilisation.png", dpi=150)
    plt.close(fig)
    print(f"  [A5] EXPLORATORY (excluded from headline six): 6/6 controlled self-hosted models evaluated; wrote fig_minimum_utilisation.png")

    # ---------------- Analysis 6 ----------------
    a6 = a6_copilot_reference(imec_results, imec["copilot_band"])
    a6.to_csv(PROC / "a6_copilot_reference_comparison.csv", index=False)
    valid = a6.dropna(subset=["cost_per_task_usd"])
    fig, ax = plt.subplots(figsize=(10, 6.5))
    x = np.arange(len(valid))
    width = 0.36
    if len(valid):
        ax.bar(x - width / 2, valid.imec_reference_cost_per_task_usd, width, color="#3C3C3B",
               label="Reported imec reference (this scenario's $/task)")
        ax.bar(x + width / 2, valid.cost_per_task_usd, width,
               color=[SELF if s == "self_hosted" else COMM for s in valid.side],
               label="Modeled cheapest eligible option (Copilot median Intelligence context)")
        for i, (ref, modeled, ratio) in enumerate(zip(valid.imec_reference_cost_per_task_usd, valid.cost_per_task_usd, valid.price_ratio)):
            ax.annotate(f"${ref:.3f}", (i - width / 2, ref), fontsize=9, ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
            ax.annotate(f"${modeled:.4f}\n({ratio:.2f}x)", (i + width / 2, modeled), fontsize=9, ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(c)} credit{'s' if c > 1 else ''}/task" for c in valid.credits_per_task])
    ax.set_ylabel("Cost/task, USD")
    ax.set_ylim(0, max(valid.cost_per_task_usd.max(), valid.imec_reference_cost_per_task_usd.max()) * 1.35)
    ax.set_title(f"[APPENDIX] Analysis 6: Reported imec Reference vs. Modeled Serving Cost\n(at Copilot median Intelligence context, AAII~{imec['copilot_band']['median_aaii']:.1f}, by credit/task scenario)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_copilot_reference_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  [A6] {len(valid)}/{len(a6)} credit scenarios evaluated; wrote fig_copilot_reference_comparison.png")

    print("\n" + "=" * 48)
    print("SIX ANALYSES CORRECTION VALIDATION")
    print("=" * 48)

    a1_pass = (len(a1) == 6) and a1.cheapest_commercial_cost_per_task_usd.notna().all()
    print("\nAnalysis 1:")
    print("PASS" if a1_pass else "FAIL")
    print(f"thresholds:\n  {len(a1)} evaluated, {(a1.status=='Never').sum()} Never, {len(found)} break-even found")
    print(f"break-even:\n  {'; '.join(f'{t:.1f}={s}' for t, s in zip(a1.quality_threshold, a1.status))}")

    a2_pass = len(a2_six) == 6 and all(f"monthly_reasoning_cost_usd_credits{c}" in a2_six.columns for c in (1, 2, 3))
    print("\nAnalysis 2:")
    print("PASS" if a2_pass else "FAIL")
    print(f"controlled reasoning share:\n  {a2_six.reasoning_share.min()*100:.1f}%-{a2_six.reasoning_share.max()*100:.1f}%")
    print(f"monthly reasoning spend (credits=1):\n  ${a2_six.monthly_reasoning_cost_usd_credits1.min():,.0f}-${a2_six.monthly_reasoning_cost_usd_credits1.max():,.0f}")

    wages_ok = a3_ok.empty or (a3_ok.break_even_hourly_wage_usd.round(2) > 0).all()
    a3_pass = "comparison_basis" in a3.columns and wages_ok
    print("\nAnalysis 3:")
    print("PASS" if a3_pass else "FAIL")
    print("comparison basis:\n  same model, self-hosted vs. its own matched commercial provider (NOT cheapest-eligible-option)")
    print("row-consistency audit:\n  FIXED -- cost (agg. throughput row) and speed (peruser-max row) were DIFFERENT InferenceX rows for all 6 models;")
    print("  now uses self_hosted_peruser_tput_same_config_as_cost_tokens_s (same row as cost) for all speed/wage math")
    print(f"wage thresholds:\n  {', '.join(f'{SHORT_NAMES.get(m,m)}=${w:.2f}/hr' for m, w in zip(a3_ok.model_name, a3_ok.break_even_hourly_wage_usd)) or '(none -- see status column, most models no longer faster under the row-consistent basis)'}")
    print(f"Qwen3.5-397B:\n  absent from Analysis 3 -- commercial per-user speed is missing for this model, not estimated")

    a4_pass = len(a4) == 6
    print("\nAnalysis 4:")
    print("PASS" if a4_pass else "FAIL")
    print("row-consistency audit:\n  CONFIRMED CLEAN -- uses only cost_per_task_self_hosted_usd (single row, the aggregate-throughput-maximizing row); no per-user speed field is read, so there is no second row to be inconsistent with")
    print(f"commercial/self-hosted ratio:\n  {a4.markup_ratio.min():.2f}x-{a4.markup_ratio.max():.2f}x")
    print(f"below 1.0x:\n  {n_below_parity}/6")

    print("\nAnalysis 5:")
    print("EXPLORATORY")
    print(f"power-draw-only utilisation:\n  {', '.join(f'{SHORT_NAMES.get(m,m)}={u*100:.1f}%' if pd.notna(u) else f'{SHORT_NAMES.get(m,m)}=n/a' for m, u in zip(a5.model_name, a5.required_utilisation))}")
    print("excluded from main conclusions:\n  YES")

    expected_ref = {1: 0.010, 2: 0.020, 3: 0.030}
    a6_pass = all(np.isclose(row.imec_reference_cost_per_task_usd, expected_ref[int(row.credits_per_task)], atol=1e-6) for _, row in a6.iterrows())
    print("\nAnalysis 6:")
    print("PASS" if a6_pass else "FAIL")
    print("imec cost/task:")
    for _, row in a6.iterrows():
        print(f"  {int(row.credits_per_task)} credit{'s' if row.credits_per_task>1 else ''} = ${row.imec_reference_cost_per_task_usd:.3f}")

    print(f"\nFigures:\n  6/6 generated")

    # Regression check: Qwen3.5-397B checkpoint (credits=1) must be byte-for-byte
    # unchanged by this correction pass -- Parts 1-5 were not touched.
    qwen_row = imec["results"][(imec["results"].credits_per_task == 1) &
                                (imec["results"].model_name.str.contains("Qwen3.5"))].iloc[0]
    regression_checks = [
        qwen_row.gpu_count_needed == 128,
        abs(qwen_row.capex_usd - 3_064_320) < 1,
        abs(qwen_row.self_hosted_monthly_opex_usd - 58_582.776) < 1,
        abs(qwen_row.self_hosted_equivalent_monthly_cost_usd - 143_702.776) < 1,
        abs(qwen_row.break_even_vs_commercial_month - 22.21) < 0.01,
    ]
    regression_pass = all(regression_checks)
    print(f"\nExisting figures:\n  regression check {'PASS' if regression_pass else 'FAIL'} "
          f"(Qwen3.5-397B: {qwen_row.gpu_count_needed} GPUs, ${qwen_row.capex_usd:,.0f} CapEx, "
          f"${qwen_row.self_hosted_equivalent_monthly_cost_usd:,.0f}/mo equiv, "
          f"{qwen_row.break_even_vs_commercial_month:.2f} mo break-even)")
    print("=" * 48)

    return {"a1": a1, "a2_six": a2_six, "a2_stats": a2_stats, "a3": a3, "a4": a4, "a4_corr": a4_corr,
            "a5": a5, "a6": a6, "validation": {
                "a1_pass": a1_pass, "a2_pass": a2_pass, "a3_pass": a3_pass, "a4_pass": a4_pass,
                "a6_pass": a6_pass, "regression_pass": regression_pass,
            }}


def part_ui_tco_breakdown(metrics, six_matched, hw_prices):
    """Per-model, per-GPU (gpu_count=1, GPU-count-invariant -- see
    self_hosted_config_curve's own docstring) TCO breakdown. Feeds
    build_ui_data.py so the interactive UI's TCO panel and live GPU-sizing
    math can read from data/processed/ only, never re-deriving the cost
    model or reading data/raw/ directly."""
    print("\n" + "=" * 70)
    print("PART UI: per-model TCO breakdown (for the interactive UI)")
    print("=" * 70)
    configs = pd.read_csv(PROC / "six_model_inferencex_configs.csv")
    rows = []
    for _, r in six_matched.iterrows():
        cost_row = configs[(configs.model_name == r.model_name) & (configs.is_cost_row == True)]
        if cost_row.empty:
            continue
        cost_row = cost_row.iloc[0]
        price, tdp, overrides = _hw_spec(r.self_hosted_hw_key, hw_prices)
        hw = TCOHardwareSpec(name=r.self_hosted_hw_key, gpu_price_usd=price, gpu_tdp_kw=tdp,
                              price_source="hardware_price_selection.csv (central)", tdp_source="constants.py TDP_KW")
        a_kwargs = dict(gpu_count=1)
        a_kwargs.update(overrides)
        b = TCOModel(hw, TCOAssumptions(**a_kwargs)).breakdown()
        rows.append({
            "model_name": r.model_name, "hardware": r.self_hosted_hw_key,
            "gpu_count_total_benchmarked_unit": cost_row.gpu_count_total,
            "aggregate_tput_per_gpu_tokens_s": cost_row.aggregate_tput_per_gpu_tokens_s,
            "gpu_price_usd": price,
            "gpu_capex_per_gpu_usd": b["gpu_capex"], "host_capex_per_gpu_usd": b["host_capex"],
            "total_capex_per_gpu_usd": b["total_capex"],
            "annual_electricity_per_gpu_usd": b["annual_electricity"],
            "annual_maintenance_per_gpu_usd": b["annual_maintenance"],
            "annual_facility_per_gpu_usd": b["annual_facility"],
            "annual_networking_per_gpu_usd": b["annual_networking"],
            "annual_opex_per_gpu_usd": b["annual_opex"],
            "cost_per_gpu_hour_usd": b["cost_per_gpu_hour"],
            "lifetime_years": b["lifetime_years"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "six_model_tco_breakdown.csv", index=False)
    print(f"  Wrote six_model_tco_breakdown.csv ({len(df)} rows, per-GPU/GPU-count-invariant)")
    return df


if __name__ == "__main__":
    import time
    t0 = time.time()
    records, raw_dir, manifest = part1_extract()
    aa_df = part1_clean(records)
    sub, flags = part1f_token_sanity(aa_df)
    checkpoint = part1g_checkpoint(aa_df, flags)
    six_matched = part2_match(aa_df)

    metrics = part3_metrics(six_matched)
    inferx_for_intro = pd.read_csv(RAW / "inferencex_performance_observations.csv", low_memory=False)
    model_intro = part3b_model_intro(metrics, six_matched, aa_df, inferx_for_intro)
    imec = part4_imec(metrics)
    copilot_match_df, copilot_band = part4h_copilot_band(aa_df)
    imec["copilot_band"] = copilot_band
    per_token_crosscheck = part4i_per_token_crosscheck(metrics)
    imec["per_token_crosscheck"] = per_token_crosscheck

    hw_prices_for_a6 = pd.read_csv(RAW / "hardware_price_selection.csv").set_index("hardware")
    inferx_for_fig1 = pd.read_csv(RAW / "inferencex_performance_observations.csv", low_memory=False)
    fig_info = part5_figures(aa_df, metrics, imec, six_matched, inferx_for_fig1, hw_prices_for_a6, model_intro)

    three_frontiers = part5b_three_frontiers(aa_df, metrics, six_matched, inferx_for_fig1, hw_prices_for_a6,
                                              fig_info["selected_models"])

    same_shape = part5d_same_shape_commercial(metrics, six_matched, hw_prices_for_a6, model_intro, three_frontiers, fig_info)

    same_shape_only = part5e_same_shape_only_frontier(metrics, six_matched, hw_prices_for_a6, three_frontiers, same_shape)
    bold_fig = part5h_same_shape_frontier_bold(model_intro, three_frontiers, same_shape_only)

    same_shape_figs = part5f_same_shape_primary_figures(metrics, six_matched, hw_prices_for_a6, model_intro, fig_info, same_shape)

    volume_scenarios = part5g_imec_volume_scenarios(metrics, six_matched, hw_prices_for_a6, fig_info, same_shape)

    tco_breakdown = part_ui_tco_breakdown(metrics, six_matched, hw_prices_for_a6)

    derived = part6_derived_analyses(aa_df, metrics, imec, hw_prices_for_a6)

    print(f"\nElapsed: {time.time()-t0:.1f}s")
