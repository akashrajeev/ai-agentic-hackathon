from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Iterable

import pandas as pd
from pydantic import BaseModel, ValidationError


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic models matching the raw data schemas
# ---------------------------------------------------------------------------


class Residence(BaseModel):
    """
    Matches objects inside entries in users.json under the 'residence' key.
    Example:
      "residence": {
        "city": "Audincourt",
        "lat": "47.4836",
        "lng": "6.8403"
      }
    """

    city: str
    lat: str
    lng: str


class User(BaseModel):
    """
    Matches top-level objects in users.json.
    Example keys:
      first_name, last_name, birth_year, salary, job, iban, residence, description
    """

    first_name: str
    last_name: str
    birth_year: int
    salary: int
    job: str
    iban: str
    residence: Residence
    description: str


class Location(BaseModel):
    """
    Matches entries in locations.json.
    Example:
      {
        "biotag": "RGNR-LNAA-7FF-AUD-0",
        "timestamp": "2087-01-01T19:46:18",
        "lat": 47.4692,
        "lng": 6.8217,
        "city": "Audincourt"
      }
    """

    biotag: str
    timestamp: str
    lat: float
    lng: float
    city: str


class SMS(BaseModel):
    """
    Matches entries in sms.json.
    Schema:
      { "sms": "<full SMS thread as a single string>" }
    """

    sms: str


class Mail(BaseModel):
    """
    Matches entries in mails.json.
    Schema:
      { "mail": "<full email thread as a single string>" }
    """

    mail: str


class Transaction(BaseModel):
    """
    Matches rows in transactions.csv.

    Header:
      transaction_id,sender_id,recipient_id,transaction_type,amount,location,
      payment_method,sender_iban,recipient_iban,balance_after,description,timestamp
    """

    transaction_id: str
    sender_id: str
    recipient_id: Optional[str]
    transaction_type: str
    amount: float
    location: Optional[str]
    payment_method: Optional[str]
    sender_iban: Optional[str]
    recipient_iban: Optional[str]
    balance_after: float
    description: Optional[str]
    timestamp: str


# ---------------------------------------------------------------------------
# Data loader with robust parsing and lookup dictionaries
# ---------------------------------------------------------------------------


class DataLoader:
    """
    Utility for loading the Reply Mirror data into structured Pydantic models.

    - Transactions are loaded from CSV via pandas and returned as a list[Transaction].
    - JSON datasets (users, locations, SMS, mails) are loaded into fast lookup dicts.
    - Malformed rows / records are logged and skipped, never causing hard failure.
    """

    def __init__(self, base_dir: Optional[Path | str] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None

    # ---------------------------- helper methods ----------------------------

    def _resolve_path(self, path: Path | str) -> Path:
        p = Path(path)
        if not p.is_absolute() and self.base_dir is not None:
            p = self.base_dir / p
        return p

    @staticmethod
    def _normalize_optional(value) -> Optional[str]:
        """
        Normalize optional string-like fields coming from pandas.
        Empty strings, NaN, and None become None; everything else becomes str.
        """
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        s = str(value)
        return s if s.strip() != "" else None

    # ------------------------- transactions (CSV) ---------------------------

    def load_transactions(self, csv_path: Path | str) -> List[Transaction]:
        """
        Load transactions.csv into a list of Transaction objects.

        Strong error handling:
        - CSV read issues raise immediately (to catch corrupted files).
        - Individual malformed rows are logged with row index and skipped.
        """
        path = self._resolve_path(csv_path)

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            logger.exception("Failed to read transactions CSV at %s", path)
            raise

        required_columns = [
            "transaction_id",
            "sender_id",
            "recipient_id",
            "transaction_type",
            "amount",
            "location",
            "payment_method",
            "sender_iban",
            "recipient_iban",
            "balance_after",
            "description",
            "timestamp",
        ]
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"transactions.csv missing expected columns: {missing}")

        transactions: List[Transaction] = []
        for idx, row in df.iterrows():
            try:
                transaction = Transaction(
                    transaction_id=str(row["transaction_id"]),
                    sender_id=str(row["sender_id"]),
                    recipient_id=self._normalize_optional(row.get("recipient_id")),
                    transaction_type=str(row["transaction_type"]),
                    amount=float(row["amount"]),
                    location=self._normalize_optional(row.get("location")),
                    payment_method=self._normalize_optional(row.get("payment_method")),
                    sender_iban=self._normalize_optional(row.get("sender_iban")),
                    recipient_iban=self._normalize_optional(row.get("recipient_iban")),
                    balance_after=float(row["balance_after"]),
                    description=self._normalize_optional(row.get("description")),
                    timestamp=str(row["timestamp"]),
                )
                transactions.append(transaction)
            except (TypeError, ValueError, ValidationError) as exc:
                logger.warning(
                    "Skipping malformed transaction row %s: %s", idx, exc, exc_info=True
                )
                continue

        return transactions

    # ------------------------------ users JSON ------------------------------

    def load_users_by_iban(self, json_path: Path | str) -> Dict[str, User]:
        """
        Load users.json into a dict keyed by IBAN.
        This provides a stable join key to transactions that reference IBANs.
        """
        path = self._resolve_path(json_path)
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            logger.exception("Failed to read users JSON at %s", path)
            raise

        if not isinstance(raw, list):
            raise ValueError("users.json is expected to be a JSON array")

        users_by_iban: Dict[str, User] = {}
        for idx, item in enumerate(raw):
            try:
                user = User.model_validate(item)
            except ValidationError as exc:
                logger.warning(
                    "Skipping malformed user record %s in %s: %s",
                    idx,
                    path,
                    exc,
                    exc_info=True,
                )
                continue

            if user.iban in users_by_iban:
                logger.warning(
                    "Duplicate IBAN %s in users.json; keeping first occurrence", user.iban
                )
                continue

            users_by_iban[user.iban] = user

        return users_by_iban

    # --------------------------- locations JSON ----------------------------

    def load_locations_by_biotag(
        self, json_path: Path | str
    ) -> Dict[str, List[Location]]:
        """
        Load locations.json into a dict keyed by BioTag (biotag field).
        Each key maps to a list of Location records ordered as in the file.
        """
        path = self._resolve_path(json_path)
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            logger.exception("Failed to read locations JSON at %s", path)
            raise

        if not isinstance(raw, list):
            raise ValueError("locations.json is expected to be a JSON array")

        by_biotag: Dict[str, List[Location]] = {}
        for idx, item in enumerate(raw):
            try:
                loc = Location.model_validate(item)
            except ValidationError as exc:
                logger.warning(
                    "Skipping malformed location record %s in %s: %s",
                    idx,
                    path,
                    exc,
                    exc_info=True,
                )
                continue

            by_biotag.setdefault(loc.biotag, []).append(loc)

        return by_biotag

    # ------------------------------ SMS JSON -------------------------------

    SMS_TO_PATTERN = re.compile(r"^To:\s*(.+)$", re.MULTILINE)

    def _extract_sms_recipient(self, sms_text: str) -> Optional[str]:
        """
        Extract the "To: ..." value from an SMS thread block.
        Used to key SMS messages for fast lookup.
        """
        match = self.SMS_TO_PATTERN.search(sms_text)
        if match:
            return match.group(1).strip()
        return None

    def load_sms_by_recipient(self, json_path: Path | str) -> Dict[str, List[SMS]]:
        """
        Load sms.json into a dict keyed by the recipient (the 'To:' line).

        Many SMS entries represent multi-message threads but the underlying
        JSON schema always wraps them in a single 'sms' string field.
        """
        path = self._resolve_path(json_path)
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            logger.exception("Failed to read SMS JSON at %s", path)
            raise

        if not isinstance(raw, list):
            raise ValueError("sms.json is expected to be a JSON array")

        by_recipient: Dict[str, List[SMS]] = {}
        for idx, item in enumerate(raw):
            try:
                sms = SMS.model_validate(item)
            except ValidationError as exc:
                logger.warning(
                    "Skipping malformed SMS record %s in %s: %s",
                    idx,
                    path,
                    exc,
                    exc_info=True,
                )
                continue

            recipient = self._extract_sms_recipient(sms.sms) or "_unknown"
            by_recipient.setdefault(recipient, []).append(sms)

        return by_recipient

    # ------------------------------ mails JSON -----------------------------

    MAIL_TO_PATTERN = re.compile(r"^To:\s*.*<([^>]+)>", re.MULTILINE)

    def _extract_mail_recipient(self, mail_text: str) -> Optional[str]:
        """
        Extract the primary recipient email address from the mail header.
        """
        match = self.MAIL_TO_PATTERN.search(mail_text)
        if match:
            return match.group(1).strip()
        return None

    def load_mails_by_recipient(self, json_path: Path | str) -> Dict[str, List[Mail]]:
        """
        Load mails.json into a dict keyed by recipient email address.
        """
        path = self._resolve_path(json_path)
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            logger.exception("Failed to read mails JSON at %s", path)
            raise

        if not isinstance(raw, list):
            raise ValueError("mails.json is expected to be a JSON array")

        by_recipient: Dict[str, List[Mail]] = {}
        for idx, item in enumerate(raw):
            try:
                mail = Mail.model_validate(item)
            except ValidationError as exc:
                logger.warning(
                    "Skipping malformed mail record %s in %s: %s",
                    idx,
                    path,
                    exc,
                    exc_info=True,
                )
                continue

            recipient = self._extract_mail_recipient(mail.mail) or "_unknown"
            by_recipient.setdefault(recipient, []).append(mail)

        return by_recipient

    # ---------------------------- convenience API --------------------------

    def load_all(
        self,
        transactions_csv: Path | str,
        users_json: Path | str,
        locations_json: Path | str,
        sms_json: Path | str,
        mails_json: Path | str,
    ) -> Dict[str, object]:
        """
        Convenience method to load all core datasets at once.

        Returns a dict with keys:
          - 'transactions': list[Transaction]
          - 'users_by_iban': dict[str, User]
          - 'locations_by_biotag': dict[str, list[Location]]
          - 'sms_by_recipient': dict[str, list[SMS]]
          - 'mails_by_recipient': dict[str, list[Mail]]
        """
        return {
            "transactions": self.load_transactions(transactions_csv),
            "users_by_iban": self.load_users_by_iban(users_json),
            "locations_by_biotag": self.load_locations_by_biotag(locations_json),
            "sms_by_recipient": self.load_sms_by_recipient(sms_json),
            "mails_by_recipient": self.load_mails_by_recipient(mails_json),
        }


__all__ = [
    "Residence",
    "User",
    "Location",
    "SMS",
    "Mail",
    "Transaction",
    "DataLoader",
]

