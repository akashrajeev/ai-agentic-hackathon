from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Optional

from data_loader import Transaction
from feature_engineering import FeatureSnapshot
from identity_resolution import ResolvedIdentity


@dataclass(slots=True)
class ContextAssembler:
    """
    Assemble a compact Markdown snapshot for LLM review.

    The payload is intentionally concise to control cost while still surfacing
    the strongest evidence: who the user is, how this transaction compares to
    baseline behavior, recent locations, and recent potentially relevant comms.
    """

    def build_context(
        self,
        transaction: Transaction,
        identity: ResolvedIdentity,
        features: FeatureSnapshot,
        rule_summary: Optional[str] = None,
    ) -> str:
        user = identity.user
        user_name = (
            f"{user.first_name} {user.last_name}" if user else identity.sender_id
        )

        lines = [
            "# Fraud Review Context",
            "",
            "## Identity",
            f"- Sender ID: `{identity.sender_id}`",
            f"- User: **{user_name}**",
        ]

        if user:
            lines.extend(
                [
                    f"- Residence city: `{user.residence.city}`",
                ]
            )

        lines.extend(
            [
                "",
                "## Transaction",
                f"- Transaction ID: `{transaction.transaction_id}`",
                f"- Type: `{transaction.transaction_type}`",
                f"- Amount: `{transaction.amount:.2f}`",
                f"- Balance After: `{transaction.balance_after:.2f}`",
                f"- Timestamp: `{transaction.timestamp}`",
                f"- Recipient ID: `{transaction.recipient_id or 'unknown'}`",
                f"- Merchant / Location: `{transaction.location or 'unknown'}`",
                f"- Payment Method: `{transaction.payment_method or 'unknown'}`",
                f"- Description: {transaction.description or 'No description'}",
                "",
                "## Behavioral Signals",
                f"- New recipient: `{features.is_new_recipient}` | Known counterparty: `{features.is_known_counterparty}`",
                f"- Amount vs sender avg: `{features.amount_ratio_to_average:.2f}x` | vs counterparty avg: `{features.amount_ratio_to_pair_average:.2f}x`",
                f"- Wallet/device used: `{features.uses_wallet_or_device}` | Marketplace+wallet: `{features.marketplace_wallet_combo}`",
                f"- Missing description: `{features.description_missing}` | Low balance: `{features.low_balance}`",
                f"- Location mismatch: `{features.location_mismatch}` | Off-hours: `{features.is_off_hours}`",
                f"- Routine match: `{features.routine_pattern_match}` | Monthly cadence: `{features.pair_has_monthly_cadence}`",
                f"- Phishing signals: `{features.phishing_signal_count}` | Hours since: `{features.suspicious_message_recency_hours if features.suspicious_message_recency_hours is not None else 'unknown'}`",
            ]
        )

        if rule_summary:
            lines.extend(["", "## Deterministic Rule Summary", f"- {rule_summary}"])

        lines.extend(["", "## Recent Locations"])
        if identity.location_history:
            for location in self._sorted_recent_locations(identity)[:1]:
                lines.append(
                    f"- `{location.timestamp}` | `{location.city}` | lat `{location.lat}` lng `{location.lng}`"
                )
        else:
            lines.append("- No location history linked.")

        lines.extend(["", "## Recent SMS"])
        if features.phishing_signal_count > 0 and identity.sms_matches:
            for sms in self._sorted_recent_sms(identity)[:1]:
                lines.append(self._format_sms_bullet(sms.sms))
        else:
            lines.append("- No phishing-linked SMS evidence.")

        lines.extend(["", "## Recent Emails"])
        if features.phishing_signal_count > 0 and identity.mail_matches:
            for mail in self._sorted_recent_mails(identity)[:1]:
                lines.append(self._format_mail_bullet(mail.mail))
        else:
            lines.append("- No phishing-linked email evidence.")

        return "\n".join(lines)

    def _sorted_recent_locations(self, identity: ResolvedIdentity):
        return sorted(
            identity.location_history,
            key=lambda item: self._parse_iso_datetime(item.timestamp) or datetime.min,
            reverse=True,
        )

    def _sorted_recent_sms(self, identity: ResolvedIdentity):
        return sorted(
            identity.sms_matches,
            key=lambda item: self._extract_sms_datetime(item.sms) or datetime.min,
            reverse=True,
        )

    def _sorted_recent_mails(self, identity: ResolvedIdentity):
        return sorted(
            identity.mail_matches,
            key=lambda item: self._extract_mail_datetime(item.mail) or datetime.min,
            reverse=True,
        )

    def _extract_sms_datetime(self, sms_text: str) -> Optional[datetime]:
        for line in sms_text.splitlines():
            if line.startswith("Date: "):
                return self._parse_iso_datetime(line[6:].strip())
        return None

    def _extract_mail_datetime(self, mail_text: str) -> Optional[datetime]:
        for line in mail_text.splitlines():
            if line.startswith("Date: "):
                try:
                    return self._normalize_datetime(
                        parsedate_to_datetime(line[6:].strip())
                    )
                except (TypeError, ValueError, IndexError):
                    return None
        return None

    @staticmethod
    def _parse_iso_datetime(value: str) -> Optional[datetime]:
        try:
            return ContextAssembler._normalize_datetime(datetime.fromisoformat(value))
        except ValueError:
            return None

    @staticmethod
    def _normalize_datetime(value: datetime) -> datetime:
        if value.tzinfo is None:
            return value
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def _format_sms_bullet(self, sms_text: str) -> str:
        date = self._extract_line_value(sms_text, "Date") or "unknown date"
        sender = self._extract_line_value(sms_text, "From") or "unknown sender"
        preview = self._extract_message_preview(sms_text)
        return f"- `{date}` | **{sender}** | {preview}"

    def _format_mail_bullet(self, mail_text: str) -> str:
        date = self._extract_line_value(mail_text, "Date") or "unknown date"
        sender = self._extract_line_value(mail_text, "From") or "unknown sender"
        subject = self._extract_line_value(mail_text, "Subject") or "No subject"
        return f"- `{date}` | **{sender}** | Subject: {subject}"

    @staticmethod
    def _extract_line_value(text: str, header: str) -> Optional[str]:
        pattern = re.compile(rf"^{re.escape(header)}:\s*(.+)$", re.MULTILINE)
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _extract_message_preview(text: str, max_length: int = 160) -> str:
        message = ContextAssembler._extract_line_value(text, "Message")
        if not message:
            message = " ".join(line.strip() for line in text.splitlines() if line.strip())
        message = " ".join(message.split())
        if len(message) <= max_length:
            return message
        return f"{message[: max_length - 3]}..."
