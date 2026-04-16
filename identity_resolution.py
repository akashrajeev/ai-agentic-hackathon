from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional

from data_loader import Location, Mail, SMS, Transaction, User


@dataclass(slots=True)
class ResolvedIdentity:
    sender_id: str
    biotag: Optional[str]
    sender_iban: Optional[str]
    user: Optional[User]
    email_alias: Optional[str]
    sms_matches: List[SMS]
    mail_matches: List[Mail]
    location_history: List[Location]


class IdentityResolver:
    """
    Resolve a transaction sender into the best available user-centric identity.

    The dataset does not provide one universal primary key across transactions,
    users, locations, SMS, and emails, so this resolver layers several
    deterministic heuristics:
    - direct IBAN -> user lookup
    - sender_id -> biotag/location lookup
    - derived first.last@example.com email alias
    - content-based SMS and email matching using user profile clues
    """

    def __init__(
        self,
        users_by_iban: Dict[str, User],
        locations_by_biotag: Dict[str, List[Location]],
        sms_by_recipient: Dict[str, List[SMS]],
        mails_by_recipient: Dict[str, List[Mail]],
    ) -> None:
        self.users_by_iban = users_by_iban
        self.locations_by_biotag = locations_by_biotag
        self.sms_by_recipient = sms_by_recipient
        self.mails_by_recipient = mails_by_recipient
        self.all_sms = [sms for bucket in sms_by_recipient.values() for sms in bucket]
        self.all_mails = [mail for bucket in mails_by_recipient.values() for mail in bucket]

    def resolve_transaction(self, transaction: Transaction) -> ResolvedIdentity:
        user = self._resolve_user(transaction)
        biotag = transaction.sender_id if transaction.sender_id in self.locations_by_biotag else None
        email_alias = self._make_email_alias(user) if user else None

        sms_matches = self._resolve_sms_matches(transaction.sender_id, user)
        mail_matches = self._resolve_mail_matches(user)
        location_history = self.locations_by_biotag.get(biotag or "", [])

        return ResolvedIdentity(
            sender_id=transaction.sender_id,
            biotag=biotag,
            sender_iban=transaction.sender_iban,
            user=user,
            email_alias=email_alias,
            sms_matches=sms_matches,
            mail_matches=mail_matches,
            location_history=location_history,
        )

    def _resolve_user(self, transaction: Transaction) -> Optional[User]:
        if transaction.sender_iban and transaction.sender_iban in self.users_by_iban:
            return self.users_by_iban[transaction.sender_iban]
        return None

    def _resolve_sms_matches(self, sender_id: str, user: Optional[User]) -> List[SMS]:
        candidates: List[SMS] = []

        direct_keys = [sender_id]
        if user:
            direct_keys.extend(
                [
                    user.iban,
                    user.first_name,
                    f"{user.first_name} {user.last_name}",
                    user.residence.city,
                ]
            )

        for key in direct_keys:
            if key:
                candidates.extend(self.sms_by_recipient.get(key, []))

        if candidates:
            return self._dedupe_sms(candidates)

        if not user:
            return []

        search_terms = self._user_search_terms(user)
        matches: List[SMS] = []
        for sms in self.all_sms:
            haystack = sms.sms.lower()
            if any(term in haystack for term in search_terms):
                matches.append(sms)
        return self._dedupe_sms(matches)

    def _resolve_mail_matches(self, user: Optional[User]) -> List[Mail]:
        if not user:
            return []

        candidates: List[Mail] = []
        email_alias = self._make_email_alias(user)
        if email_alias:
            candidates.extend(self.mails_by_recipient.get(email_alias, []))

        if candidates:
            return self._dedupe_mails(candidates)

        search_terms = self._user_search_terms(user)
        if email_alias:
            search_terms.add(email_alias.lower())

        matches: List[Mail] = []
        for mail in self.all_mails:
            haystack = mail.mail.lower()
            if any(term in haystack for term in search_terms):
                matches.append(mail)
        return self._dedupe_mails(matches)

    @staticmethod
    def _make_email_alias(user: Optional[User]) -> Optional[str]:
        if not user:
            return None
        first = re.sub(r"[^a-z0-9]+", "-", user.first_name.lower()).strip("-")
        last = re.sub(r"[^a-z0-9]+", "-", user.last_name.lower()).strip("-")
        if not first or not last:
            return None
        return f"{first}.{last}@example.com"

    @staticmethod
    def _user_search_terms(user: User) -> set[str]:
        return {
            user.first_name.lower(),
            user.last_name.lower(),
            user.residence.city.lower(),
            user.job.lower(),
        }

    @staticmethod
    def _dedupe_sms(items: List[SMS]) -> List[SMS]:
        seen: set[str] = set()
        result: List[SMS] = []
        for item in items:
            if item.sms in seen:
                continue
            seen.add(item.sms)
            result.append(item)
        return result

    @staticmethod
    def _dedupe_mails(items: List[Mail]) -> List[Mail]:
        seen: set[str] = set()
        result: List[Mail] = []
        for item in items:
            if item.mail in seen:
                continue
            seen.add(item.mail)
            result.append(item)
        return result


__all__ = ["ResolvedIdentity", "IdentityResolver"]
