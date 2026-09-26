"""CostModel interface — Stage 2. See AGENTS.md §2/§6 and docs/part_a_cost_model.md.

Every backend (our own on-prem formula, the LLMCalc-derived formula, a future
CloudCostModel) implements this so optimizer/ (Stage 4) can call
cost_per_million_tokens() uniformly regardless of which TCO methodology is
behind it — this is the actual mechanism for "leverage existing TCO models":
pluggable adapters behind one interface, not a single hard-coded formula.
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class CostModel(ABC):
    @abstractmethod
    def cost_per_gpu_hour(self, **kwargs) -> float:
        """Returns $/GPU-hour. Units must be explicit in the concrete class's
        docstring — currency and per-GPU-vs-per-server basis are the two
        places unit bugs hide."""
        raise NotImplementedError

    def cost_per_million_tokens(self, tokens_per_sec_per_gpu: float, **kwargs) -> float:
        gpu_hr = self.cost_per_gpu_hour(**kwargs)
        tokens_per_hr = tokens_per_sec_per_gpu * 3600
        if tokens_per_hr <= 0:
            raise ValueError("tokens_per_sec_per_gpu must be positive.")
        return (gpu_hr / tokens_per_hr) * 1_000_000
