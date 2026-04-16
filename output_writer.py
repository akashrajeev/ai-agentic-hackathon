from __future__ import annotations

from pathlib import Path


def write_fraudulent_ids(transaction_ids: list[str], output_path: Path) -> None:
    """
    Competition-safe output writer:
    - one transaction id per line
    - ASCII output
    - no headers, no extra text
    """
    clean_ids = [tx_id.strip() for tx_id in transaction_ids if tx_id and tx_id.strip()]
    output_path.write_text("\n".join(clean_ids), encoding="ascii")


__all__ = ["write_fraudulent_ids"]
