"""Regression tests: run the pipeline once, then assert against the CSVs it
writes to data/processed/. Every assertion here reads a persisted CSV rather
than parsing stdout, so a failure always points at a specific file + row.

Run with: PYTHONPATH=src pytest tests/test_regression.py -v
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


@pytest.fixture(scope="session", autouse=True)
def run_pipeline_once():
    """Runs `python -m llmqualicost.pipeline` once for the whole test session."""
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": __import__("os").environ.get("PATH", "")}
    result = subprocess.run(
        [sys.executable, "-m", "llmqualicost.pipeline"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, (
        f"Pipeline exited {result.returncode}\n--- stdout tail ---\n{result.stdout[-4000:]}\n"
        f"--- stderr tail ---\n{result.stderr[-4000:]}"
    )
    return result


def test_qwen35_397b_regression():
    """Qwen3.5-397B @ credits_per_task=1: 128 GPUs, $3,064,320 CapEx, $143,703/month."""
    df = pd.read_csv(PROC / "imec_break_even_results.csv")
    row = df[(df.credits_per_task == 1) & (df.model_name.str.contains("Qwen3.5"))].iloc[0]
    assert row.gpu_count_needed == 128
    assert abs(row.capex_usd - 3_064_320) < 1
    assert abs(row.self_hosted_equivalent_monthly_cost_usd - 143_703) < 1


def test_ds_v41_flash_same_shape():
    """DS-V4.1-Flash, same workload shape (token-matched credits, scenario A / output-only):
    CapEx $966,720, OpEx $14,665/month, break-even 10.8 mo (b) / 2.0 mo (a) vs its own API,
    31.9 months vs imec's $45K/month reference.
    """
    df = pd.read_csv(PROC / "imec_volume_scenario_a_b.csv")
    sub = df[(df.model == "DS-V4.1-Flash") & (df.scenario == "A: output-only")]

    for _, row in sub.iterrows():
        assert row.gpu_count_needed == 16
        assert abs(row.capex_usd - 966_720) < 1
        assert abs(row.self_hosted_monthly_opex_usd - 14_665) < 1
        assert abs(row.be_vs_45k_month - 31.9) < 0.05

    lower_b = sub[sub["mode"] == "lower_b"].iloc[0]
    upper_a = sub[sub["mode"] == "upper_a"].iloc[0]
    assert abs(lower_b.be_vs_commercial_month - 10.8) < 0.05
    assert abs(upper_a.be_vs_commercial_month - 2.0) < 0.05


def _pareto_frontier(points):
    """Same non-dominated-point filter the pipeline itself uses (x, y both
    maximized; a point is on the frontier iff no other point dominates it)."""
    def dominates(q, p):
        return q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"])
    return [p for i, p in enumerate(points)
            if not any(dominates(q, p) for j, q in enumerate(points) if j != i)]


def test_floor39_overall_frontier():
    """Intelligence Index >= 39 floor: overall frontier has 13 points, 12 self-hosted.
    Recomputed here (not read from a pre-computed frontier CSV) directly from the
    per-point CSVs the pipeline writes, using the same dominance rule pipeline.py uses,
    as an independent check that the frontier is reproducible from the point data.
    """
    self_pts = pd.read_csv(PROC / "fig2_same_shape_points_self_hosted.csv")
    comm_pts = pd.read_csv(PROC / "fig2_same_shape_points_commercial_lower_b.csv")

    FLOOR = 39.0
    self_f = self_pts[self_pts.intelligence_index >= FLOOR]
    comm_f = comm_pts[comm_pts.intelligence_index >= FLOOR]

    points = (
        [{"x": r.x, "y": r.y, "self_hosted": True} for r in self_f.itertuples()]
        + [{"x": r.x, "y": r.y, "self_hosted": False} for r in comm_f.itertuples()]
    )
    frontier = _pareto_frontier(points)
    n_self = sum(1 for p in frontier if p["self_hosted"])

    assert len(frontier) == 13
    assert n_self == 12


def test_short_input_mode_reproduces_original_numbers():
    """The original (pre-same-shape-correction) short-input commercial-cost mode must
    still reproduce byte-for-byte what it always did: DS-V4.1-Flash's commercial cost at
    its own token-matched credits/task is $8,400/month, and Kimi K3's self-hosted
    break-even against its own (short-input-priced) API is 25.9 months.
    """
    df = pd.read_csv(PROC / "same_shape_headline_results.csv")
    sub = df[(df.credits_label == "token-matched") & (df["mode"] == "short_input")]

    ds = sub[sub.model == "DS-V4.1-Flash"].iloc[0]
    assert abs(ds.commercial_monthly_cost_usd - 8400) < 1

    kimi = sub[sub.model == "Kimi K3"].iloc[0]
    assert abs(kimi.be_vs_commercial_month - 25.9) < 0.05
