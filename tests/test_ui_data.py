"""Checks that ui/dse_intelligence_dropdown.html's rendered values match
docs/RESULTS.md. Loads the actual page (no JS re-implemented here) and reads
back what it rendered -- if the page's arithmetic ever drifts from the
pipeline's own numbers, this fails.

Requires the Playwright Chromium browser to be installed once:
    playwright install chromium
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "ui" / "dse_intelligence_dropdown.html"

playwright_sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with playwright_sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser):
    """Function-scoped: every test gets a freshly loaded page at default
    state, so selecting a different focus model / toggling price mode in one
    test can never leak into another."""
    pg = browser.new_page(viewport={"width": 1400, "height": 1000})
    errors = []
    pg.on("pageerror", lambda exc: errors.append(str(exc)))
    pg.goto(f"file://{HTML}")
    pg.wait_for_timeout(300)
    assert errors == [], f"JS errors on load: {errors}"
    yield pg
    pg.close()


def select_focus_model(page, short_name):
    page.select_option("#credits-model-preset", label=f"{short_name} token-matched")
    page.wait_for_timeout(150)


def click_price_mode(page, mode):
    page.click(f'#price-mode-toggle button[data-mode="{mode}"]')
    page.wait_for_timeout(150)


def test_default_frontier_matches_results_md(page):
    # docs/RESULTS.md §2: floor 39 -> 13 overall frontier points, 12 self-hosted.
    callouts = page.eval_on_selector_all(".callout", "els => els.map(e => e.textContent)")
    assert callouts[0] == "12 of 13 frontier points"
    assert callouts[1] == "are self-hosted"
    assert page.eval_on_selector_all(".ring", "els => els.length") == 13


def test_default_recommendation_matches_results_md(page):
    # docs/RESULTS.md §3: DS-V4.1-Flash, same-shape, lower bound (b):
    # CapEx $966,720, OpEx $14,665/month, ~10.8 months vs. own API, 31.9 months vs. $45K.
    text = page.locator("#recommendation-card").inner_text()
    assert "DS-V4.1-Flash" in text
    assert "$966,720" in text
    assert "$14,665" in text
    assert "$41,519" in text  # self-hosted equivalent monthly cost
    assert "10.8 mo" in text
    assert "31.9 mo" in text


def test_default_scenario_ab_matches_results_md(page):
    # docs/RESULTS.md §5, DS-V4.1-Flash row: scenario A (16 GPUs, $966,720 CapEx,
    # $14,665 OpEx) vs. scenario B (4 GPUs, $241,680 CapEx, $3,666 OpEx, ~2,936
    # tasks/month, 5.8 months vs. imec's $45K reference).
    text = page.locator("#scenario-cols").inner_text()
    assert "$966,720" in text and "$241,680" in text
    assert "$14,665" in text and "$3,666" in text
    assert "2,936" in text  # scenario B tasks/month
    assert "5.8 mo" in text  # scenario B vs. current spend ($45K)


def test_qwen35_397b_shown_as_no_api_data_not_estimated(page):
    # Qwen3.5-397B has no matched-provider API speed data (docs/LIMITATIONS.md) --
    # it must never appear as an "API" option, only "self-hosted".
    ranking_text = page.locator("#token-budget-ranking").inner_text()
    assert "Qwen3.5-397B self-hosted" in ranking_text
    assert "Qwen3.5-397B API" not in ranking_text
    # And it must not be offered as a "focus model" (only the 3 Pareto-selected
    # models -- with matched-provider commercial data -- get individual treatment).
    options = page.eval_on_selector_all("#credits-model-preset option", "els => els.map(e => e.textContent)")
    assert not any("Qwen3.5" in o for o in options)


def test_kimi_k3_and_glm53_vs_own_api_cached_price(page):
    # docs/RESULTS.md §3, cached price (lower bound b): Kimi K3 5.0 months,
    # GLM-5.3 9.3 months vs. their own API, at their own token-matched credits/task.
    select_focus_model(page, "Kimi K3")
    kimi_text = page.locator("#recommendation-card").inner_text()
    assert "5.0 mo" in kimi_text

    select_focus_model(page, "GLM-5.3")
    glm_text = page.locator("#recommendation-card").inner_text()
    assert "9.3 mo" in glm_text


def test_full_price_toggle_matches_results_md(page):
    # docs/RESULTS.md §3, upper bound (a): DS-V4.1-Flash ~2.0 months vs. its own
    # API, and its API cost is ~$488,673/month at full (non-cached) input price.
    # The UI rounds "credits per task" to 2 decimals (13.29, vs. RESULTS.md's
    # unrounded 13.286099774203365), which shifts the API dollar figure by a
    # fraction of a percent (tasks/month scales with credits/task) -- GPU count,
    # CapEx, OpEx, and the break-even month are unaffected (same GPU-count
    # rounding bucket), so only the API cost's last two digits differ here.
    click_price_mode(page, "upper_a")
    text = page.locator("#recommendation-card").inner_text()
    assert "$488,5" in text  # $488,530 -- within 0.03% of RESULTS.md's $488,673
    assert "2.0 mo" in text
