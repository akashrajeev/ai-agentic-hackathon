from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import mean
from typing import Dict, List, Optional
import re

from data_loader import Transaction
from identity_resolution import ResolvedIdentity


PHISHING_KEYWORDS = (
    "urgent",
    "verify",
    "suspicious",
    "account lock",
    "locked",
    "security",
    "secure",
    "confirm",
    "payment failed",
    "renew",
)


@dataclass(slots=True)
class FeatureSnapshot:
    historical_count: int
    sender_average_amount: float
    sender_max_amount: float
    amount_ratio_to_average: float
    pair_transaction_count: int
    pair_average_amount: float
    amount_ratio_to_pair_average: float
    is_new_recipient: bool
    is_known_counterparty: bool
    hours_since_last_sender_tx: Optional[float]
    recent_sender_tx_count_24h: int
    low_balance: bool
    transaction_hour: int
    is_off_hours: bool
    recent_location_city: Optional[str]
    transaction_city_hint: Optional[str]
    location_mismatch: bool
    phishing_signal_count: int
    suspicious_message_recency_hours: Optional[float]
    normalized_description: str
    recurring_description_count: int
    pair_has_monthly_cadence: bool
    is_salary_like: bool
    is_rent_like: bool
    is_subscription_like: bool
    routine_pattern_match: bool
    plausible_household_spend: bool
    description_missing: bool
    uses_wallet_or_device: bool
    marketplace_wallet_combo: bool


class TransactionFeatureEngineer:
    def __init__(self, transactions: List[Transaction]) -> None:
        self.transactions = transactions
        self.sender_histories = self._build_sender_histories(transactions)
        self.transaction_index = {tx.transaction_id: idx for idx, tx in enumerate(transactions)}

    def build_features(
        self, transaction: Transaction, identity: ResolvedIdentity
    ) -> FeatureSnapshot:
        sender_history = self.sender_histories.get(transaction.sender_id, [])
        current_timestamp = self._parse_timestamp(transaction.timestamp)
        current_index = self.transaction_index.get(transaction.transaction_id, -1)

        previous_transactions = [
            tx
            for tx in sender_history
            if self.transaction_index.get(tx.transaction_id, -1) < current_index
        ]
        previous_amounts = [tx.amount for tx in previous_transactions]
        average_amount = mean(previous_amounts) if previous_amounts else transaction.amount
        max_amount = max(previous_amounts) if previous_amounts else transaction.amount

        pair_history = [
            tx
            for tx in previous_transactions
            if tx.recipient_id and tx.recipient_id == transaction.recipient_id
        ]
        pair_amounts = [tx.amount for tx in pair_history]
        pair_average_amount = (
            mean(pair_amounts) if pair_amounts else transaction.amount
        )

        previous_recipients = {
            tx.recipient_id for tx in previous_transactions if tx.recipient_id
        }
        is_new_recipient = bool(transaction.recipient_id) and (
            transaction.recipient_id not in previous_recipients
        )
        is_known_counterparty = bool(transaction.recipient_id) and not is_new_recipient

        sender_previous_timestamps = [
            self._parse_timestamp(tx.timestamp)
            for tx in previous_transactions
            if self._parse_timestamp(tx.timestamp) is not None
        ]
        last_sender_tx_time = sender_previous_timestamps[-1] if sender_previous_timestamps else None
        hours_since_last_sender_tx = (
            (current_timestamp - last_sender_tx_time).total_seconds() / 3600.0
            if current_timestamp and last_sender_tx_time
            else None
        )

        recent_sender_tx_count_24h = 0
        if current_timestamp:
            for ts in sender_previous_timestamps:
                hours = (current_timestamp - ts).total_seconds() / 3600.0
                if 0 <= hours <= 24:
                    recent_sender_tx_count_24h += 1

        recent_location_city = (
            identity.location_history[-1].city if identity.location_history else None
        )
        transaction_city_hint = self._infer_transaction_city(transaction.location)
        location_mismatch = bool(
            recent_location_city
            and transaction_city_hint
            and recent_location_city.lower() not in transaction_city_hint.lower()
        )

        phishing_timestamps = self._collect_phishing_signal_times(identity)
        suspicious_message_recency_hours = None
        if current_timestamp and phishing_timestamps:
            deltas = [
                (current_timestamp - ts).total_seconds() / 3600.0
                for ts in phishing_timestamps
                if 0 <= (current_timestamp - ts).total_seconds()
            ]
            if deltas:
                suspicious_message_recency_hours = min(deltas)

        normalized_description = self._normalize_description(transaction.description)
        recurring_description_count = sum(
            1
            for tx in previous_transactions
            if self._normalize_description(tx.description) == normalized_description
        )
        pair_has_monthly_cadence = self._has_monthly_cadence(pair_history, current_timestamp)
        is_salary_like = "salary payment" in normalized_description
        is_rent_like = "rent payment" in normalized_description
        is_subscription_like = any(
            token in normalized_description
            for token in (
                "subscription",
                "monthly plan",
                "insurance monthly premium",
                "internet bill",
                "mobile phone monthly plan",
                "health insurance monthly premium",
            )
        ) or (
            transaction.transaction_type.lower() == "direct debit"
            and transaction.amount <= 150
        )
        plausible_household_spend = any(
            token in normalized_description
            for token in (
                "coffee",
                "mobile phone",
                "insurance",
                "internet bill",
                "subscription",
                "rent payment",
                "salary payment",
                "health insurance",
                "rideshare app",
            )
        ) or (
            transaction.transaction_type.lower() == "in-person payment"
            and transaction.amount <= 50
        ) or (
            transaction.transaction_type.lower() == "e-commerce"
            and transaction.amount <= 120
        )
        routine_pattern_match = any(
            (
                is_salary_like and len(pair_history) >= 2 and pair_has_monthly_cadence,
                is_rent_like and len(pair_history) >= 2 and pair_has_monthly_cadence,
                is_subscription_like
                and (
                    len(pair_history) >= 1
                    or recurring_description_count >= 1
                    or plausible_household_spend
                ),
            )
        )

        description_missing = not bool(transaction.description and transaction.description.strip())
        payment_method = (transaction.payment_method or "").lower()
        uses_wallet_or_device = payment_method in {
            "paypal",
            "googlepay",
            "mobile device",
            "smartwatch",
        }
        marketplace_wallet_combo = (
            uses_wallet_or_device
            and ("marketplace" in normalized_description or "marketplace" in (transaction.location or "").lower())
        )

        return FeatureSnapshot(
            historical_count=len(previous_transactions),
            sender_average_amount=average_amount,
            sender_max_amount=max_amount,
            amount_ratio_to_average=(
                transaction.amount / average_amount if average_amount > 0 else 1.0
            ),
            pair_transaction_count=len(pair_history),
            pair_average_amount=pair_average_amount,
            amount_ratio_to_pair_average=(
                transaction.amount / pair_average_amount
                if pair_average_amount > 0
                else 1.0
            ),
            is_new_recipient=is_new_recipient,
            is_known_counterparty=is_known_counterparty,
            hours_since_last_sender_tx=hours_since_last_sender_tx,
            recent_sender_tx_count_24h=recent_sender_tx_count_24h,
            low_balance=transaction.balance_after < 150.0,
            transaction_hour=current_timestamp.hour if current_timestamp else -1,
            is_off_hours=bool(
                current_timestamp and (current_timestamp.hour < 6 or current_timestamp.hour >= 23)
            ),
            recent_location_city=recent_location_city,
            transaction_city_hint=transaction_city_hint,
            location_mismatch=location_mismatch,
            phishing_signal_count=len(phishing_timestamps),
            suspicious_message_recency_hours=suspicious_message_recency_hours,
            normalized_description=normalized_description,
            recurring_description_count=recurring_description_count,
            pair_has_monthly_cadence=pair_has_monthly_cadence,
            is_salary_like=is_salary_like,
            is_rent_like=is_rent_like,
            is_subscription_like=is_subscription_like,
            routine_pattern_match=routine_pattern_match,
            plausible_household_spend=plausible_household_spend,
            description_missing=description_missing,
            uses_wallet_or_device=uses_wallet_or_device,
            marketplace_wallet_combo=marketplace_wallet_combo,
        )

    @staticmethod
    def _build_sender_histories(
        transactions: List[Transaction],
    ) -> Dict[str, List[Transaction]]:
        histories: Dict[str, List[Transaction]] = {}
        ordered = sorted(
            transactions,
            key=lambda tx: (
                TransactionFeatureEngineer._parse_timestamp(tx.timestamp) or datetime.min
            ),
        )
        for tx in ordered:
            histories.setdefault(tx.sender_id, []).append(tx)
        return histories

    @staticmethod
    def _parse_timestamp(value: str) -> Optional[datetime]:
        try:
            return TransactionFeatureEngineer._normalize_datetime(
                datetime.fromisoformat(value)
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _infer_transaction_city(location: Optional[str]) -> Optional[str]:
        if not location:
            return None
        if " - " in location:
            return location.split(" - ", 1)[0].strip()
        return location.strip()

    def _collect_phishing_signal_times(self, identity: ResolvedIdentity) -> List[datetime]:
        timestamps: List[datetime] = []

        for sms in identity.sms_matches:
            text = sms.sms.lower()
            if any(keyword in text for keyword in PHISHING_KEYWORDS):
                ts = self._extract_sms_timestamp(sms.sms)
                if ts:
                    timestamps.append(ts)

        for mail in identity.mail_matches:
            text = mail.mail.lower()
            if any(keyword in text for keyword in PHISHING_KEYWORDS):
                ts = self._extract_mail_timestamp(mail.mail)
                if ts:
                    timestamps.append(ts)

        return timestamps

    def _extract_sms_timestamp(self, sms_text: str) -> Optional[datetime]:
        marker = "Date: "
        for line in sms_text.splitlines():
            if line.startswith(marker):
                return self._parse_timestamp(line[len(marker) :].strip())
        return None

    def _extract_mail_timestamp(self, mail_text: str) -> Optional[datetime]:
        marker = "Date: "
        for line in mail_text.splitlines():
            if line.startswith(marker):
                raw = line[len(marker) :].strip()
                try:
                    from email.utils import parsedate_to_datetime

                    return self._normalize_datetime(parsedate_to_datetime(raw))
                except (TypeError, ValueError, IndexError):
                    return None
        return None

    @staticmethod
    def _normalize_datetime(value: datetime) -> datetime:
        if value.tzinfo is None:
            return value
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def _normalize_description(description: Optional[str]) -> str:
        if not description:
            return ""
        value = description.lower()
        value = re.sub(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
            "",
            value,
        )
        value = re.sub(r"\b\d{4}\b", "", value)
        value = re.sub(r"\s+", " ", value)
        return value.strip(" -")

    def _has_monthly_cadence(
        self, pair_history: List[Transaction], current_timestamp: Optional[datetime]
    ) -> bool:
        if not current_timestamp or len(pair_history) < 2:
            return False
        prior_dates = [
            self._parse_timestamp(tx.timestamp)
            for tx in pair_history
            if self._parse_timestamp(tx.timestamp) is not None
        ]
        if len(prior_dates) < 2:
            return False
        deltas = []
        ordered = sorted(prior_dates)
        for previous, current in zip(ordered, ordered[1:]):
            deltas.append((current - previous).days)
        if not deltas:
            return False
        avg_delta = mean(deltas)
        return 25 <= avg_delta <= 35


__all__ = ["FeatureSnapshot", "TransactionFeatureEngineer", "PHISHING_KEYWORDS"]
