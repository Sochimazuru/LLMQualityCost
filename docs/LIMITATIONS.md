# Limitations

- **Small, non-random sample.** All main-chain analyses are built on six
  controlled models and their matched commercial providers.
- **imec's reported workload is a reference figure, not a measured actual
  workload.** 30B tokens/month, $45,000/month, and 4.5M credits/month are
  taken as given third-party figures. Model-specific monthly token volume is
  derived from them and differs substantially by model.
- **Credits/task is a swept sensitivity variable**, not a measured or claimed
  fact about imec's real usage.
- **Whether imec's 30B-tokens/month figure includes input tokens is
  undetermined** (`RESULTS.md` §5, scenario A vs. B) — imec's own reported
  figures don't say, and this repository does not guess.
- **imec's actual GitHub Copilot model mix is not documented.** A
  repository-wide search found no record of which model(s) imec's Copilot
  usage actually invokes; GitHub's own billing documentation states this
  requires "the exact model mix," which isn't published. Any Copilot-related
  context here uses only the public list of Copilot-documented models, never
  a reconstruction of imec's actual spend or model mix.
- **The six controlled models are not the entire model ecosystem** — a
  cheaper or higher-Intelligence real-world alternative may exist outside
  this controlled population.
- **Mixed workload types across the six controlled models.** DeepSeek V4 Pro
  0813 and Qwen3.5 397B were benchmarked on a synthetic 1,024/8,192-token
  `isl`/`osl` grid; the other four (GLM-5.3, Kimi K3, Qwen3.8-Flash-Next,
  DeepSeek V4.1 Flash) were benchmarked on real, much longer traffic (mean
  input 87K–282K tokens). Any cross-model comparison in this repository —
  including the Pareto frontier, the six-model table, and every
  InferenceX-derived Intelligence/Second or Intelligence/Dollar figure —
  therefore mixes two different workload types. This is a property of the
  underlying InferenceX benchmark data, not a defect introduced by this
  pipeline.
- **Qwen3.5 397B has no matched-provider commercial speed** (its matched
  provider, SiliconFlow, has no recorded output speed in
  `commercial_provider_observations.csv`) — it is absent from every
  same-shape commercial view and every same-model break-even comparison, not
  estimated. It does have an AA-basis commercial observation via a
  *different* provider (Alibaba Cloud), used only where explicitly noted.
- **No new pricing, hardware-price, electricity-price, or Intelligence
  measurement is introduced anywhere in this repository.** Every number
  traces back to the six raw source files in `data/raw/` (see
  `data/raw/SOURCES.md`) plus the formulas in `METHODS.md`.
- **The power-draw-sensitivity analysis is exploratory and excluded from
  headline conclusions.** The TCO model's utilisation parameter scales power
  draw only, not serving capacity — capacity scale is represented separately
  through workload-based GPU sizing. This is never described as "imec's
  actual utilisation" anywhere in this repository — no measured utilisation
  source exists here.
- **The reasoning-tax correlation (RESULTS.md §6) is descriptive, not
  causal.** r²≈0.14 across the population is a minority of variance;
  suggestive, not predictive.
- **No analysis in this repository is characterized as "first," "novel,"
  "unique," or "unprecedented."** Related work exists for break-even
  calculators, reasoning-token cost research, latency/willingness-to-pay
  research, and commercial-markup commentary.
