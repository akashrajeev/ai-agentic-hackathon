from __future__ import annotations

from dataclasses import dataclass
from typing import List

from data_loader import Transaction
from feature_engineering import FeatureSnapshot
from identity_resolution import ResolvedIdentity


@dataclass(slots=True)
class RuleDecision:
    risk_score: int
    reasons: List[str]
    should_send_to_llm: bool
    auto_safe: bool = False
    auto_fraud: bool = False


class DeterministicRiskScorer:
    """
    Budget-aware deterministic scorer.

    - Very obvious cases can be auto-marked as fraud.
    - Medium/high risk cases are escalated to the LLM.
    - Low-risk cases are skipped to control cost and latency.
    """

    def __init__(self, llm_threshold: int = 3) -> None:
        self.llm_threshold = llm_threshold

    def evaluate(
        self,
        transaction: Transaction,
        identity: ResolvedIdentity,
        features: FeatureSnapshot,
    ) -> RuleDecision:
        score = 0
        reasons: List[str] = []
        tx_type = transaction.transaction_type.lower()

        auto_safe = False
        if features.routine_pattern_match and features.phishing_signal_count == 0:
            auto_safe = True
            reasons.append("matches established routine payment pattern")

        if (
            features.is_known_counterparty
            and features.amount_ratio_to_pair_average <= 1.15
            and features.recurring_description_count >= 1
        ):
            auto_safe = True
            reasons.append("known counterparty with stable recurring amount")

        if transaction.amount >= 1000:
            score += 2
            reasons.append("amount exceeds high-value threshold")

        if features.historical_count >= 3 and features.amount_ratio_to_average >= 2.5:
            score += 2
            reasons.append("amount is much higher than sender baseline")

        if features.pair_transaction_count >= 1 and features.amount_ratio_to_pair_average >= 1.8:
            score += 2
            reasons.append("amount deviates strongly from counterparty baseline")

        if tx_type in {"e-commerce", "withdrawal"}:
            score += 2
            reasons.append("transaction type is commonly abused")
        elif tx_type == "in-person payment" and transaction.amount > 75:
            score += 1
            reasons.append("in-person payment amount is unusually high")

        if features.is_new_recipient:
            score += 2
            reasons.append("recipient has not appeared in sender history")

        if features.recent_sender_tx_count_24h >= 3:
            score += 1
            reasons.append("sender has elevated transaction frequency in the last 24h")

        if features.is_off_hours:
            score += 1
            reasons.append("transaction occurred during off-hours")

        if features.low_balance:
            score += 1
            reasons.append("balance drops to a critically low level")

        if features.location_mismatch and tx_type in {"in-person payment", "e-commerce"}:
            score += 2
            reasons.append("transaction location conflicts with recent location history")

        if features.phishing_signal_count > 0:
            score += 2
            reasons.append("recent phishing-like communication detected")

        if (
            features.suspicious_message_recency_hours is not None
            and features.suspicious_message_recency_hours <= 72
        ):
            score += 2
            reasons.append("phishing-like communication occurred shortly before transaction")

        if features.is_subscription_like and features.plausible_household_spend:
            score -= 1
            reasons.append("looks like plausible household or subscription spend")

        if (
            features.is_known_counterparty
            and features.amount_ratio_to_pair_average <= 1.2
            and tx_type in {"transfer", "direct debit"}
        ):
            score -= 2
            reasons.append("known counterparty and stable amount lower risk")

        if features.is_salary_like or features.is_rent_like:
            score -= 3
            reasons.append("salary or rent pattern reduces fraud likelihood")

        auto_fraud = (
            features.phishing_signal_count > 0
            and tx_type in {"e-commerce", "withdrawal"}
            and (features.amount_ratio_to_average >= 2.0 or features.is_new_recipient)
            and features.low_balance
            and not features.routine_pattern_match
        )
        if auto_fraud:
            reasons.append("deterministic rule bundle indicates strong fraud pattern")

        score = max(score, 0)
        return RuleDecision(
            risk_score=score,
            reasons=reasons,
            should_send_to_llm=(
                score >= self.llm_threshold and not auto_fraud and not auto_safe
            ),
            auto_safe=auto_safe and score <= 2,
            auto_fraud=auto_fraud,
        )


__all__ = ["RuleDecision", "DeterministicRiskScorer"]
