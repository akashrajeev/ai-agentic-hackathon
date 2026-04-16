from __future__ import annotations

from dataclasses import dataclass
import re

from data_loader import Transaction


@dataclass(slots=True)
class TriageEngine:
    """
    Cheap deterministic pre-filter used to decide which transactions are worth
    sending to a heavier LLM-based review stage.
    """

    high_amount_threshold: float = 1000.0
    critically_low_balance_threshold: float = 100.0
    medium_amount_threshold: float = 250.0

    def score_transaction(self, transaction: Transaction) -> int:
        tx_type = transaction.transaction_type.lower()
        description = self._normalize_description(transaction.description)
        score = 0

        if self._looks_routine(description, tx_type):
            return 0

        if tx_type in {"e-commerce", "withdrawal"}:
            score += 2
        elif tx_type == "in-person payment":
            score += 1
        elif tx_type == "direct debit" and transaction.amount > 120:
            score += 1

        if transaction.amount >= self.high_amount_threshold:
            score += 2
        elif transaction.amount >= self.medium_amount_threshold:
            score += 1

        if transaction.balance_after < self.critically_low_balance_threshold:
            score += 2

        if transaction.payment_method and transaction.payment_method.lower() in {
            "paypal",
            "googlepay",
            "mobile device",
        }:
            score += 1

        if transaction.location and tx_type == "in-person payment" and transaction.amount > 75:
            score += 1

        if not description and tx_type in {"e-commerce", "in-person payment"}:
            score += 1

        if any(token in description for token in {"marketplace", "security", "verify"}):
            score += 1

        return score

    def is_suspicious(self, transaction: Transaction) -> bool:
        """
        Cheap prefilter that intentionally suppresses obvious routine patterns
        and only forwards transactions with enough lightweight risk evidence.
        """
        return self.score_transaction(transaction) >= 2

    def filter_suspicious(
        self, transactions: list[Transaction]
    ) -> tuple[list[Transaction], list[Transaction]]:
        """
        Split transactions into:
        - flagged: should be sent to deeper analysis
        - safe: low-priority transactions that can skip the LLM stage
        """

        flagged_transactions: list[Transaction] = []
        safe_transactions: list[Transaction] = []

        for transaction in transactions:
            if self.is_suspicious(transaction):
                flagged_transactions.append(transaction)
            else:
                safe_transactions.append(transaction)

        return flagged_transactions, safe_transactions

    @staticmethod
    def _normalize_description(description: str | None) -> str:
        if not description:
            return ""
        value = description.lower()
        value = re.sub(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
            "",
            value,
        )
        value = re.sub(r"\s+", " ", value)
        return value.strip(" -")

    @staticmethod
    def _looks_routine(description: str, tx_type: str) -> bool:
        if "salary payment" in description or "rent payment" in description:
            return True
        if tx_type == "direct debit" and any(
            token in description
            for token in (
                "monthly plan",
                "subscription",
                "insurance",
                "premium",
            )
        ):
            return True
        if tx_type == "transfer" and any(
            token in description for token in ("salary payment", "rent payment")
        ):
            return True
        return False
