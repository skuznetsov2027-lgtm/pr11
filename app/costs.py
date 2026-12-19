from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_1m_usd: float
    output_per_1m_usd: float


@dataclass(frozen=True)
class CostBreakdown:
    input_tokens: int
    output_tokens: int
    cost_usd: float
    estimated: bool


class CostCalculator:
    def __init__(
        self,
        prices: dict[tuple[str, str], ModelPrice],
        fallback_price: ModelPrice = ModelPrice(1.0, 3.0),
    ) -> None:
        self._prices = prices
        self._fallback = fallback_price

    @staticmethod
    def estimate_tokens(text: str) -> int:
        # Груба оцінка для випадків, коли usage відсутній
        return max(1, (len(text) + 3) // 4)

    def calculate(
        self,
        *,
        provider: str,
        model: str,
        prompt_text: str,
        completion_text: str,
        usage: dict[str, int] | None,
    ) -> CostBreakdown:
        if usage and "input_tokens" in usage and "output_tokens" in usage:
            in_tok = max(0, int(usage["input_tokens"]))
            out_tok = max(0, int(usage["output_tokens"]))
            estimated = False
        else:
            in_tok = self.estimate_tokens(prompt_text)
            out_tok = self.estimate_tokens(completion_text)
            estimated = True

        price = self._prices.get((provider, model), self._fallback)
        cost = (in_tok / 1_000_000.0) * price.input_per_1m_usd + (
            out_tok / 1_000_000.0
        ) * price.output_per_1m_usd

        return CostBreakdown(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            estimated=estimated,
        )