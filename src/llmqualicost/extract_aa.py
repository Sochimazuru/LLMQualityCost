"""Full raw Artificial Analysis extraction via the live public website's own
server-rendered data payload (Next.js React Server Component "flight" data
embedded in each page's initial HTML response) -- NOT screenshots, NOT the
visible rendered text. No API key is required or used by this module.

Two real data sources are combined, both server-emitted, neither guessed:
1. /models list page: a lightweight catalog (id, slug, name, creator,
   release, releaseDate, effort, isReasoning, deprecated) -- confirms the
   LIVE model count, never hardcoded.
2. /models/{slug} per-model detail pages: a rich ~90-130 field
   "currentModel" object per model (AAII, full cost/task breakdown,
   individual evaluation scores, pricing, performance) -- fetched for
   every one of the live-count models, not a sample.

Per-provider benchmark breakdowns are NOT present in this static payload
(confirmed: the providers UI is client-interaction-driven) -- recorded as
NOT AVAILABLE via this extraction method, not fabricated.

`fetch_models_list()` / `fetch_model_detail()` / `BASE` are what pipeline.py
imports and calls. `main()` below is a standalone manual-re-scrape CLI entry
point (`python -m llmqualicost.extract_aa`), not used by the pipeline itself
(which has its own caching wrapper in `part1_extract()`); it computes its own
output directory lazily so importing this module never touches the filesystem.
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://artificialanalysis.ai"

FLIGHT_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')


def decode_flight_chunks(html: str):
    chunks = FLIGHT_RE.findall(html)
    out = []
    for c in chunks:
        try:
            out.append(json.loads(c))
        except Exception:  # noqa: BLE001
            continue
    return out


def extract_balanced(text: str, key: str, open_ch="{", close_ch="}"):
    """Find `"<key>":<open_ch>` and return the balanced-bracket substring
    (handles nested braces/brackets and quoted strings with escapes)."""
    marker = f'"{key}":{open_ch}'
    idx = text.find(marker)
    if idx == -1:
        return None
    start = idx + len(f'"{key}":')
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def fetch_models_list():
    r = requests.get(f"{BASE}/models", timeout=30)
    html = r.text
    chunks = decode_flight_chunks(html)
    # The full catalog array is the chunk containing `"models":[` with the
    # most `"slug":` occurrences (identified empirically, re-verified here
    # rather than assumed at a fixed chunk index, since chunk ordering is
    # not guaranteed stable across builds).
    best = None
    for c in chunks:
        if '"models":[' in c:
            n_slugs = c.count('"slug":')
            if best is None or n_slugs > best[0]:
                best = (n_slugs, c)
    if best is None:
        return [], r.status_code, html
    arr_text = extract_balanced(best[1], "models", "[", "]")
    models = json.loads(arr_text) if arr_text else []
    # Also capture the richer "initialModels" chart-subset as a bonus,
    # separate, clearly-labeled secondary artifact.
    chart_subset = []
    for c in chunks:
        if '"initialModels":[' in c:
            arr2 = extract_balanced(c, "initialModels", "[", "]")
            if arr2:
                try:
                    chart_subset = json.loads(arr2)
                except Exception:  # noqa: BLE001
                    pass
            break
    return models, r.status_code, chart_subset


def fetch_model_detail(slug):
    url = f"{BASE}/models/{slug}"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return {"slug": slug, "http_status": r.status_code, "record": None, "error": f"HTTP {r.status_code}"}
        chunks = decode_flight_chunks(r.text)
        record = None
        for c in chunks:
            if '"currentModel":{' in c:
                obj_text = extract_balanced(c, "currentModel", "{", "}")
                if obj_text:
                    try:
                        record = json.loads(obj_text)
                        break
                    except Exception:  # noqa: BLE001
                        continue
        return {"slug": slug, "http_status": r.status_code, "record": record,
                "error": None if record else "currentModel object not found in page payload"}
    except Exception as exc:  # noqa: BLE001
        return {"slug": slug, "http_status": None, "record": None, "error": str(exc)}


def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, prefix=f"{key}."))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def write_csv(rows, path):
    import csv
    if not rows:
        path.write_text("")
        return
    cols = sorted(set().union(*[r.keys() for r in rows]))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parents[2]  # repo root (src/llmqualicost/extract_aa.py -> ../../)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    OUT = root / "data" / "raw" / f"aa_manual_scrape_{ts}"
    RAW_DIR = OUT / "aa_raw"
    TS = ts
    OUT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching AA /models list page...")
    models_list, list_status, chart_subset = fetch_models_list()
    n_live = len(models_list)
    print(f"/models: HTTP {list_status}, LIVE model count = {n_live} (never hardcoded)")

    (RAW_DIR / "aa_models_list_response_raw.json").write_text(json.dumps(models_list, indent=2))
    (RAW_DIR / "aa_chart_subset_response_raw.json").write_text(json.dumps(chart_subset, indent=2))
    write_csv([flatten(m) for m in models_list], OUT / "aa_models_raw.csv")
    (OUT / "aa_models_raw.json").write_text(json.dumps(models_list, indent=2))

    slugs = [m["slug"] for m in models_list if m.get("slug")]
    print(f"Fetching {len(slugs)} individual model detail pages (this will take several minutes)...")

    details = []
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_model_detail, s): s for s in slugs}
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            details.append(res)
            if res["record"] is None:
                errors.append(res)
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(slugs)} model pages processed ({len(errors)} errors so far)", flush=True)

    print(f"Done: {len(details)} processed, {len(errors)} errors")

    rich_records = [d["record"] for d in details if d["record"] is not None]
    (RAW_DIR / "aa_model_details_response_raw.json").write_text(json.dumps(rich_records, indent=2))
    (OUT / "aa_model_details_raw.json").write_text(json.dumps(rich_records, indent=2))
    write_csv([flatten(r) for r in rich_records], OUT / "aa_model_details_raw.csv")

    # Derived per-topic RAW/FLATTENED views (same source records, no re-fetch,
    # per the mission's requested file split -- pricing/performance/cost/
    # eval-token views are all sub-selections of the one rich record).
    def sub(record, keys):
        return {k: record.get(k) for k in keys if k in record}

    pricing_keys = [k for k in (rich_records[0].keys() if rich_records else [])
                     if "price" in k.lower() or "cache" in k.lower()]
    perf_keys = [k for k in (rich_records[0].keys() if rich_records else [])
                  if any(t in k.lower() for t in ["speed", "time", "latency", "throughput", "response"])]
    cost_task_keys = [k for k in (rich_records[0].keys() if rich_records else [])
                        if "intelligenceindex" in k.lower() and ("cost" in k.lower() or "token" in k.lower() or "time" in k.lower())]
    eval_keys = ["gpqa", "hle", "critpt", "scicode", "tauBanking", "tau2", "terminalbenchV21", "terminalbenchV40",
                  "terminalbenchHard", "gdpval", "gdpvalNormalized", "gdpPdfAllPass", "lcr", "ifbench", "aime25",
                  "livecodebench", "mmmuPro", "apexAgents", "analystAgent", "automationBenchPartialScore",
                  "enterpriseOpsGym", "omniscience", "omniscienceBreakdown", "mlcrOverall", "briefcaseBreakdown",
                  "briefcaseTotalCost", "itBenchSre"]

    pricing_rows = [flatten({"slug": r.get("slug")} | sub(r, pricing_keys)) for r in rich_records]
    perf_rows = [flatten({"slug": r.get("slug")} | sub(r, perf_keys)) for r in rich_records]
    cost_task_rows = [flatten({"slug": r.get("slug")} | sub(r, cost_task_keys)) for r in rich_records]
    eval_rows = [flatten({"slug": r.get("slug")} | sub(r, eval_keys)) for r in rich_records]

    write_csv(pricing_rows, OUT / "aa_pricing_raw.csv")
    (OUT / "aa_pricing_raw.json").write_text(json.dumps(pricing_rows, indent=2, default=str))
    write_csv(perf_rows, OUT / "aa_performance_raw.csv")
    (OUT / "aa_performance_raw.json").write_text(json.dumps(perf_rows, indent=2, default=str))
    write_csv(cost_task_rows, OUT / "aa_cost_per_task_raw.csv")
    (OUT / "aa_cost_per_task_raw.json").write_text(json.dumps(cost_task_rows, indent=2, default=str))
    write_csv(eval_rows, OUT / "aa_evaluation_results_raw.csv")
    (OUT / "aa_evaluation_results_raw.json").write_text(json.dumps(eval_rows, indent=2, default=str))

    # Providers: NOT AVAILABLE via this extraction method -- documented honestly.
    not_available_note = {
        "NOT_AVAILABLE": True,
        "reason": "Per-provider benchmark/pricing breakdown is loaded via client-side interaction "
                  "(a 'choose a provider' UI control) on artificialanalysis.ai, not present in the "
                  "server-rendered page payload this extraction method reads. Confirmed by direct "
                  "inspection of the decoded page payload: only UI label strings for 'providers' were "
                  "found, no structured per-provider records.",
    }
    (OUT / "aa_providers_raw.json").write_text(json.dumps(not_available_note, indent=2))
    (OUT / "aa_providers_raw.csv").write_text("")
    (OUT / "aa_evaluation_token_counts_raw.json").write_text(json.dumps({
        "NOT_SEPARATELY_AVAILABLE": True,
        "reason": "Evaluation-level token counts are not exposed as a separate structure; token/cost "
                  "figures are present at the aggregate Intelligence-Index-task level only (see "
                  "aa_cost_per_task_raw.json's nested cost/token breakdown objects, which DO include "
                  "input/cacheRead/cacheWrite/output/reasoning sub-fields per model).",
    }, indent=2))
    (OUT / "aa_evaluation_token_counts_raw.csv").write_text("")

    manifest = {
        "source": "Artificial Analysis",
        "retrieval_timestamp_utc": TS,
        "extraction_method": "Live website server-rendered payload (Next.js flight data), NOT the paid /api/v2 "
                              "(no API key configured anywhere in this repository -- verified, see task notes)",
        "authentication_method": "None (public website, no auth header)",
        "endpoints_used": [f"{BASE}/models (catalog)", f"{BASE}/models/{{slug}} (per-model detail, one request per model)"],
        "models_list_http_status": list_status,
        "n_models_live_catalog": n_live,
        "n_models_chart_subset_bonus": len(chart_subset),
        "n_model_detail_pages_fetched": len(slugs),
        "n_model_detail_pages_successful": len(rich_records),
        "n_model_detail_pages_failed": len(errors),
        "fields_per_rich_record": len(rich_records[0].keys()) if rich_records else 0,
        "providers_endpoint_status": "NOT_AVAILABLE (client-interaction-driven, not in static payload)",
        "evaluation_token_counts_status": "NOT_SEPARATELY_AVAILABLE (aggregated into cost-per-task breakdown instead)",
        "errors_sample": errors[:15],
    }
    (OUT / "aa_extraction_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({k: v for k, v in manifest.items() if k != "errors_sample"}, indent=2, default=str))


if __name__ == "__main__":
    main()
