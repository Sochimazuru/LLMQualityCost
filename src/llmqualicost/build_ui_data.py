"""Generates ui/dse_intelligence_dropdown.html's embedded data blob.

Reads ONLY data/processed/ CSVs (never data/raw/, never re-derives any
number) -- every value the UI shows is copy-pasted, in the arithmetic sense,
from a number `llmqualicost.pipeline` already computed and wrote to disk.
The UI's own JS then does live arithmetic (GPU sizing, TCO scaling,
break-even, Pareto-frontier recomputation) using exactly the formulas in
docs/METHODS.md, on top of this fixed per-model data -- never a second,
diverging implementation of the pipeline's own economics.

Usage: PYTHONPATH=src python3 -m llmqualicost.build_ui_data
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROC = ROOT / "data" / "processed"
UI = ROOT / "ui"

SHORT_NAMES = {
    "GLM-5.3 (max)": "GLM-5.3",
    "Kimi K3 (max)": "Kimi K3",
    "Qwen3.8-Flash-Next": "Qwen3.8-FN",
    "DeepSeek V4.1 Flash (Reasoning, Max Effort)": "DS-V4.1-Flash",
    "DeepSeek V4 Pro 0813 (Reasoning, Max Effort)": "DS-V4-Pro",
    "Qwen3.5 397B A17B (Reasoning)": "Qwen3.5-397B",
}
MODEL_COLORS = {
    "GLM-5.3 (max)": "#1b9e77",
    "Kimi K3 (max)": "#d95f02",
    "Qwen3.8-Flash-Next": "#7570b3",
    "DeepSeek V4.1 Flash (Reasoning, Max Effort)": "#e7298a",
    "DeepSeek V4 Pro 0813 (Reasoning, Max Effort)": "#66a61e",
    "Qwen3.5 397B A17B (Reasoning)": "#a17b02",
}

IMEC_TOKENS_PER_MONTH = 30_000_000_000
IMEC_REPORTED_SPEND_USD = 45_000.0
IMEC_CREDITS_PER_MONTH = 4_500_000


def build():
    metrics = pd.read_csv(PROC / "six_model_metrics.csv")
    intro = pd.read_csv(PROC / "six_model_intro.csv")
    configs = pd.read_csv(PROC / "six_model_inferencex_configs.csv")
    match = pd.read_csv(PROC / "six_model_aa_match.csv")
    cache_price = pd.read_csv(PROC / "same_shape_cache_price_lookup.csv")
    tco = pd.read_csv(PROC / "six_model_tco_breakdown.csv")
    headline = pd.read_csv(PROC / "same_shape_headline_results.csv")

    self_pts = pd.read_csv(PROC / "fig2_same_shape_points_self_hosted.csv")
    comm_lb = pd.read_csv(PROC / "fig2_same_shape_points_commercial_lower_b.csv")
    comm_ua = pd.read_csv(PROC / "fig2_same_shape_points_commercial_upper_a.csv")

    cache_by_model = cache_price.set_index("model_name")["cache_hit_price_per_1m"].to_dict()
    cost_rows = configs[configs.is_cost_row == True].set_index("model_name")
    tco_by_model = tco.set_index("model_name")

    models = {}
    for _, r in metrics.iterrows():
        name = r.model_name
        intro_row = intro[intro.model_name == name].iloc[0]
        match_row = match[match.model_name == name].iloc[0]
        cost_row = cost_rows.loc[name] if name in cost_rows.index else None
        has_api_speed = bool(pd.notna(r.capability_per_second_peruser_commercial))

        self_hosted = None
        if name in tco_by_model.index:
            t = tco_by_model.loc[name]
            self_hosted = {
                "hardware": t.hardware,
                "gpu_count_total_benchmarked_unit": int(t.gpu_count_total_benchmarked_unit),
                "aggregate_tput_per_gpu_tokens_s": float(t.aggregate_tput_per_gpu_tokens_s),
                "gpu_price_usd": float(t.gpu_price_usd),
                "gpu_capex_per_gpu_usd": float(t.gpu_capex_per_gpu_usd),
                "host_capex_per_gpu_usd": float(t.host_capex_per_gpu_usd),
                "total_capex_per_gpu_usd": float(t.total_capex_per_gpu_usd),
                "annual_electricity_per_gpu_usd": float(t.annual_electricity_per_gpu_usd),
                "annual_maintenance_per_gpu_usd": float(t.annual_maintenance_per_gpu_usd),
                "annual_facility_per_gpu_usd": float(t.annual_facility_per_gpu_usd),
                "annual_networking_per_gpu_usd": float(t.annual_networking_per_gpu_usd),
                "annual_opex_per_gpu_usd": float(t.annual_opex_per_gpu_usd),
                "cost_per_gpu_hour_usd": float(t.cost_per_gpu_hour_usd),
                "lifetime_years": float(t.lifetime_years),
            }

        cache_price_val = cache_by_model.get(name)
        commercial = {
            "provider": match_row.commercial_provider,
            "has_api_speed": has_api_speed,
            "input_price_per_1m": float(match_row.commercial_input_price_per_1m),
            "output_price_per_1m": float(match_row.commercial_output_price_per_1m),
            "cache_hit_price_per_1m": (float(cache_price_val) if pd.notna(cache_price_val) else None),
        } if has_api_speed else {
            "provider": match_row.commercial_provider,
            "has_api_speed": False,
            "input_price_per_1m": None, "output_price_per_1m": None, "cache_hit_price_per_1m": None,
        }

        models[name] = {
            "short_name": SHORT_NAMES.get(name, name),
            "color": MODEL_COLORS.get(name, "#3F98BD"),
            "total_parameters_b": float(intro_row.total_parameters_b) if pd.notna(intro_row.total_parameters_b) else None,
            "intelligence_index": float(r.intelligence_index_score),
            "tokens_per_task": float(r.tokens_per_task),
            "input_per_output_ratio": float(cost_row.input_per_output_ratio) if cost_row is not None else None,
            "token_matched_credits_per_task": float(intro_row.token_matched_credits_per_task),
            "self_hosted": self_hosted,
            "commercial": commercial,
        }

    def _pts(df, kind):
        out = []
        for _, p in df.iterrows():
            d = {"x": float(p.x), "y": float(p.y), "model": p.model,
                 "intelligence_index": float(p.intelligence_index)}
            if kind == "self":
                d.update({"hardware": p.hardware, "gpu_count": int(p.gpu_count),
                          "concurrency": int(p.concurrency), "is_cost_row": bool(p.is_cost_row)})
            else:
                d.update({"provider": p.provider})
            out.append(d)
        return out

    data = {
        "meta": {
            "imec_tokens_per_month": IMEC_TOKENS_PER_MONTH,
            "imec_reported_spend_usd": IMEC_REPORTED_SPEND_USD,
            "imec_credits_per_month": IMEC_CREDITS_PER_MONTH,
            "floor_default": 39,
            "seconds_per_month": 30 * 24 * 3600,
        },
        "models": models,
        "pareto_points": {
            "self_hosted": _pts(self_pts, "self"),
            "commercial_lower_b": _pts(comm_lb, "comm"),
            "commercial_upper_a": _pts(comm_ua, "comm"),
        },
        "selected_models": sorted(set(headline["model"].tolist()), key=lambda s: headline["model"].tolist().index(s)),
    }
    return data


def write_into_html(data, html_path):
    text = html_path.read_text()
    payload = json.dumps(data, indent=None, separators=(",", ":"))
    marker_re = re.compile(
        r"(const DATA = )(\{.*?\})(;\s*// __END_DATA__)", re.DOTALL
    )
    new_text, n = marker_re.subn(lambda m: m.group(1) + payload + m.group(3), text)
    if n != 1:
        raise RuntimeError(
            f"Expected exactly one 'const DATA = {{...}}; // __END_DATA__' marker in {html_path}, found {n}. "
            "The UI HTML's data block markers may have been edited/removed."
        )
    html_path.write_text(new_text)
    print(f"Wrote {len(payload):,} bytes of data into {html_path}")


if __name__ == "__main__":
    data = build()
    write_into_html(data, UI / "dse_intelligence_dropdown.html")
