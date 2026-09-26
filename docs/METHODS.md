# Methods

This document explains the formulas, data sources, and modeling choices behind
`src/llmqualicost/pipeline.py`. For the actual numbers, see `RESULTS.md`. For
known gaps and caveats, see `LIMITATIONS.md`.

## 1. Two independent measurement systems

- **Artificial Analysis (AA)** measures *what a model can do* — its
  Intelligence Index score, and the reasoning/answer tokens it uses to reach
  that score on AA's own task suite. AA has no concept of GPUs, concurrency,
  or serving throughput.
- **InferenceX** (SemiAnalysis) measures *how a model runs* — tokens/second
  (aggregate, per-GPU, and per-user/interactivity), at specific
  hardware/precision/concurrency configurations. InferenceX has no concept of
  "how good" a model's output is.

Neither system alone answers "how much intelligence per second/dollar does
this deployment deliver." Combining a model's AA Intelligence Index with its
InferenceX throughput and TCO-modeled cost is what makes Intelligence per
Token/Second/Dollar computable.

Six controlled models anchor the whole analysis: each has a matched
self-hosted InferenceX configuration *and* a matched commercial provider, so
every comparison in this repo is same-model (self-hosted vs. that model's own
commercial offering), never a cross-model substitution.

## 2. Metric definitions

Raw AAII score throughout — no transformation or standardization applied:

```
intelligence_per_token  = Intelligence Index score / tokens per task
intelligence_per_second = intelligence_per_token x tokens per second per user
                         = Intelligence Index score x tasks per second per user
intelligence_per_dollar = intelligence_per_token x tokens per dollar
                         = Intelligence Index score / cost per task
```

**X-axis is per-user speed only, never aggregate GPU throughput.** Aggregate
per-GPU throughput is reserved for capacity/GPU sizing (below); mixing the two
into one "speed" number would overstate a deployment's real per-user
responsiveness by conflating batch aggregate with what one user experiences.

**Row-consistency.** Each self-hosted model is plotted as a curve, one point
per real InferenceX configuration row — never a single point that
independently combines the best-observed speed from one row with the
best-observed cost from a different row. Every point's Intelligence per
Second and Intelligence per Dollar come from the *same* InferenceX row.

## 3. TCO / cost model

All TCO mathematics goes through `src/llmqualicost/cost/tco.py`'s
`TCOModel` / `TCOHardwareSpec` / `TCOAssumptions` — one canonical cost model,
never duplicated. CapEx (GPU/server hardware) is spread over the hardware's
lifetime (36 months); OpEx (electricity, networking, facility, staff, etc.) is
a recurring monthly cost.

Two different uses of the same inputs:

- **Monthly-equivalent ownership cost** = OpEx + CapEx / lifetime. Used for
  snapshot cost comparisons (Intelligence-per-Dollar, the frontier) because
  commercial pricing has no separate upfront term to net out.
  `cost_per_task = monthly figure / tasks per month`.
- **Cumulative break-even** — a different calculation: CapEx is paid **once**,
  up front, and is never amortized inside the cumulative cash-flow comparison
  (amortizing it there would double-count CapEx across months). Cumulative
  self-hosted cost at month *m* = CapEx + OpEx × *m*; solve for the month
  where that crosses the commercial cumulative cost (or the imec $45,000/month
  reference), reporting "Never" if it never crosses within the 36-month
  lifetime.

## 4. GPU sizing

```
gpu_count_needed = ceil(monthly_token_volume / (aggregate_tput_per_gpu * seconds_per_month))
```

using the cost-basis InferenceX row's **aggregate** per-GPU throughput — never
per-user speed — then **rounded up to a whole multiple of that same row's own
benchmarked topology** (`gpu_count_total`, e.g. an 8-GPU server, a 16-GPU
rack): per-GPU throughput was measured as part of one coherent deployment
unit, not an infinitely divisible rate, so a real deployment must consist of
a whole number of that unit.

## 5. Same-workload-shape commercial pricing

**The problem this fixes.** An earlier version of this pipeline priced
matched-provider commercial serving as `output_price × tokens_per_task` —
implicitly **zero input tokens** — while the self-hosted side of the same
comparison was throughput-measured on real InferenceX traffic with
87,000–282,000-token inputs for four of the six models. Comparing a
zero-input-cost commercial price against a self-hosted deployment sized and
measured for six-figure-token real traffic is not a same-basis comparison; see
`RESULTS.md`'s correction section for what that error changed.

**The fix.** `_model_economics_at_credits()` accepts a `commercial_cost_mode`:

- `"short_input"` (kept only as the appendix/correction contrast — see
  `RESULTS.md`): `cost_per_task = output_price × tokens_per_task`. The
  original, unchanged formula.
- `"upper_a"` (upper bound): `cost_per_task = tokens_per_task × (output_price
  + input_per_output_ratio × full_input_price)` — input priced at the matched
  provider's full listed rate.
- `"lower_b"` (lower bound, primary): same shape, but input priced at the
  matched provider's own published `cache_hit_price_per_1m` — available for 5
  of the 6 matched providers (DigitalOcean, LithosAI, Alibaba Cloud,
  Databricks, DeepInfra); where a provider (SiliconFlow, for Qwen3.5 397B)
  publishes no cached-input price, that model is left out of `lower_b` rather
  than estimated.

`input_per_output_ratio` is each self-hosted comparison row's own measured
input/output ratio (`mean_input_tokens / mean_output_tokens_actual`, falling
back to `isl/osl`) — so both sides of every comparison share the same
workload shape by construction, without discarding or replacing either side's
own real measurement. Self-hosted math is identical across all three modes;
only the commercial-cost formula branches.

**Why the AA-basis background population (the 126+ non-controlled models
plotted for context) was left untouched:** AA's own `index_cost_per_task_usd`
already reflects AA's own real measured per-task cost (implied input tokens
345K–2.1M) — it was never on a short-input assumption. Borrowing a
workload-shape ratio for those background models by "nearest AAII score" was
considered and rejected: AAII score has no relationship to a model's serving
workload shape, and the six controlled models themselves split sharply into a
~1×-ratio group and a ~110–170×-ratio group with nothing in between, so
"nearest AAII" would arbitrarily coin-flip between two incompatible
assumptions.

## 6. Pareto frontier construction

A point *A* dominates point *B* if *A*'s Intelligence per Second **and**
Intelligence per Dollar are both ≥ *B*'s, with at least one strictly greater.
The frontier is the non-dominated subset of a point population — always
recomputed dynamically from the underlying data, never hard-coded. Every
`pipeline.py` run asserts, for every frontier set: every frontier point is
undominated within its own set, and every non-frontier point is dominated by
at least one point in the same set (raises immediately if not).

The primary frontier figure (`fig2_same_shape_frontiers_bold.png` /
`_floor39.png`) plots exactly two populations, both same-shape-priced: every
real self-hosted InferenceX configuration row (126 points, all six models),
and the five same-shape (`lower_b`) matched-provider commercial points
(Qwen3.5 397B excluded — no matched-provider speed data). Three
frontiers are computed over this same-shape population: self-hosted-only,
commercial-only, and the overall (self-hosted ∪ commercial) frontier — the
one the headline "N of M frontier points are self-hosted" count refers to.
The floor-39 variant filters the plotting population to Intelligence Index ≥
39 first, then **recomputes** the frontier within that filtered population
(not a re-drawing of the unfiltered frontier).

## 7. imec workload parameters and the credit-sweep / volume-scenario methodology

imec-reported figures (third-party, taken as given, never re-derived): 30
billion tokens/month, $45,000/month reported spend, 4,500,000 credits/month.

**Credits/task is a swept sensitivity variable**, not a measured or claimed
fact about imec's real usage — the true credits-per-task figure is not
documented anywhere available to this pipeline. `tasks_per_month = 4.5M
credits/month / credits_per_task`; the resulting task volume, token volume,
and cost/task are all derived from that sweep.

**Token-matched credits/task**: each model's own total tokens/task, divided by
imec's own reported tokens-per-credit ratio (30B tokens/month ÷ 4.5M
credits/month = 6,666.67 tokens/credit) — what a task built from *this
model's own* measured token usage would cost, if a credit really does
correspond to a fixed token budget at imec's own reported ratio. Not a claim
about imec's actual credit accounting.

**imec volume scenarios A and B** answer a different question: not "at what
credits/task does X happen," but "how many GPUs would imec actually need,
given its reported 30B-tokens/month figure, under two different
interpretations of what that figure counts":

- **Scenario A (output-only)**: `tasks_per_month = 30B / tokens_per_task`.
  Mathematically identical to the token-matched-credits figures above (a
  back-solved `credits_equiv = 4.5M × tokens_per_task / 30B` reproduces the
  same value) — a reframing, not a new formula.
- **Scenario B (input-inclusive)**: `tasks_per_month = 30B / ((1 +
  input_per_output_ratio) × tokens_per_task)` — assumes the 30B figure
  includes input tokens, at each model's own cost-basis-row input/output
  ratio.

Both scenarios reuse `_model_economics_at_credits()` directly via a
back-solved "equivalent credits/task" (`credits_equiv = 4.5M /
tasks_per_month_desired`) — no second GPU-sizing/CapEx/OpEx implementation.
