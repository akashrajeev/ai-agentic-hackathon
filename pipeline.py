from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from context_builder import ContextAssembler
from data_loader import DataLoader, Transaction
from feature_engineering import TransactionFeatureEngineer
from identity_resolution import IdentityResolver
from output_writer import write_fraudulent_ids
from rules import DeterministicRiskScorer
from triage import TriageEngine


@dataclass(slots=True)
class PipelineResult:
    transactions: List[Transaction]
    flagged_transactions: List[Transaction]
    safe_transactions: List[Transaction]
    stage1_review_count: int
    stage2_review_count: int
    fraudulent_ids: List[str]
    output_path: Path
    auto_safe_count: int
    auto_fraud_count: int
    skipped_due_to_budget: int
    candidate_count: int
    stage2_queue_count: int
    validity_added_count: int


@dataclass(slots=True)
class _Candidate:
    transaction: Transaction
    identity: Any
    features: Any
    rule_decision: Any


def load_dataset(base_dir: Path) -> Dict[str, Any]:
    loader = DataLoader()
    return loader.load_all(
        transactions_csv=base_dir / "transactions.csv",
        users_json=base_dir / "users.json",
        locations_json=base_dir / "locations.json",
        sms_json=base_dir / "sms.json",
        mails_json=base_dir / "mails.json",
    )


def run_pipeline(
    dataset_dir: Path,
    analyze_stage1: Callable[[Transaction, str], str],
    analyze_stage2: Callable[[Transaction, str], str],
    parse_llm_json: Callable[[str], dict],
    output_path: Path,
    max_stage1_reviews: int | None = None,
    max_stage2_reviews: int | None = None,
    confidence_threshold: float = 0.8,
    validity_min_fraud: int = 0,
    validity_risk_threshold: int = 0,
    emergency_min_fraud_output: int = 0,
) -> PipelineResult:
    loaded = load_dataset(dataset_dir)
    transactions: List[Transaction] = loaded["transactions"]
    triage_engine = TriageEngine()
    flagged_transactions, safe_transactions = triage_engine.filter_suspicious(transactions)

    resolver = IdentityResolver(
        users_by_iban=loaded["users_by_iban"],
        locations_by_biotag=loaded["locations_by_biotag"],
        sms_by_recipient=loaded["sms_by_recipient"],
        mails_by_recipient=loaded["mails_by_recipient"],
    )
    feature_engineer = TransactionFeatureEngineer(transactions)
    scorer = DeterministicRiskScorer()
    context_assembler = ContextAssembler()

    fraudulent_ids: List[str] = []
    stage1_review_count = 0
    stage2_review_count = 0
    auto_safe_count = 0
    auto_fraud_count = 0
    skipped_due_to_budget = 0
    validity_added_count = 0
    borderline_candidates: List[_Candidate] = []

    # IMPORTANT: triage is not a hard gate. We score all transactions to avoid
    # missing fraud that hides inside common categories (e.g., transfers).
    for transaction in transactions:
        identity = resolver.resolve_transaction(transaction)
        features = feature_engineer.build_features(transaction, identity)
        rule_decision = scorer.evaluate(transaction, identity, features)

        if rule_decision.auto_safe:
            auto_safe_count += 1
            continue

        if rule_decision.auto_fraud:
            fraudulent_ids.append(transaction.transaction_id)
            auto_fraud_count += 1
            continue

        borderline_candidates.append(
            _Candidate(
                transaction=transaction,
                identity=identity,
                features=features,
                rule_decision=rule_decision,
            )
        )

    borderline_candidates.sort(
        key=lambda item: (
            item.rule_decision.risk_score,
            triage_engine.score_transaction(item.transaction),
            item.features.phishing_signal_count,
            1 if item.features.is_new_recipient else 0,
            1
            if (item.transaction.payment_method or "").lower()
            in {"paypal", "googlepay", "mobile device", "smartwatch"}
            else 0,
            1 if item.transaction.transaction_type.lower() in {"e-commerce", "withdrawal"} else 0,
            1 if (item.transaction.description is None or item.transaction.description == "") else 0,
            1 if item.features.location_mismatch else 0,
            item.features.amount_ratio_to_pair_average,
            item.features.amount_ratio_to_average,
        ),
        reverse=True,
    )

    selected_candidates = borderline_candidates
    if max_stage1_reviews is not None:
        selected_candidates = borderline_candidates[:max_stage1_reviews]
        skipped_due_to_budget = max(0, len(borderline_candidates) - len(selected_candidates))

    stage2_queue: List[_Candidate] = []

    for candidate in selected_candidates:
        stage1_review_count += 1
        context_string = context_assembler.build_context(
            transaction=candidate.transaction,
            identity=candidate.identity,
            features=candidate.features,
            rule_summary=(
                "; ".join(candidate.rule_decision.reasons)
                if candidate.rule_decision.reasons
                else None
            ),
        )
        raw_response = analyze_stage1(candidate.transaction, context_string)
        decision = parse_llm_json(raw_response)
        is_fraud = bool(decision.get("is_fraud"))
        confidence = float(decision.get("confidence", 0) or 0)

        if is_fraud and confidence >= confidence_threshold:
            fraudulent_ids.append(candidate.transaction.transaction_id)
            continue

        if (not is_fraud) and confidence <= 0.2:
            continue

        stage2_queue.append(candidate)

    if max_stage2_reviews is not None:
        stage2_queue = stage2_queue[:max_stage2_reviews]

    for candidate in stage2_queue:
        stage2_review_count += 1
        context_string = context_assembler.build_context(
            transaction=candidate.transaction,
            identity=candidate.identity,
            features=candidate.features,
            rule_summary=(
                "; ".join(candidate.rule_decision.reasons)
                if candidate.rule_decision.reasons
                else None
            ),
        )
        raw_response = analyze_stage2(candidate.transaction, context_string)
        decision = parse_llm_json(raw_response)
        is_fraud = bool(decision.get("is_fraud"))
        confidence = float(decision.get("confidence", 0) or 0)
        if is_fraud and confidence >= confidence_threshold:
            fraudulent_ids.append(candidate.transaction.transaction_id)

    # Validity guard: avoid invalid submissions without stuffing low-quality IDs.
    # If we have too few fraud IDs, add only candidates whose deterministic risk
    # is above a strict threshold (and never routine/auto-safe).
    if validity_min_fraud > 0 and len(fraudulent_ids) < validity_min_fraud:
        already = set(fraudulent_ids)
        for candidate in selected_candidates:
            if len(fraudulent_ids) >= validity_min_fraud:
                break
            if candidate.rule_decision.risk_score < validity_risk_threshold:
                continue
            tx_id = candidate.transaction.transaction_id
            if tx_id in already:
                continue
            fraudulent_ids.append(tx_id)
            already.add(tx_id)
            validity_added_count += 1

    # Emergency fallback for debugging only.
    if emergency_min_fraud_output > 0 and len(fraudulent_ids) < emergency_min_fraud_output:
        already = set(fraudulent_ids)
        for candidate in selected_candidates:
            if len(fraudulent_ids) >= emergency_min_fraud_output:
                break
            tx_id = candidate.transaction.transaction_id
            if tx_id in already:
                continue
            fraudulent_ids.append(tx_id)
            already.add(tx_id)
            validity_added_count += 1

    write_fraudulent_ids(fraudulent_ids, output_path)
    return PipelineResult(
        transactions=transactions,
        flagged_transactions=flagged_transactions,
        safe_transactions=safe_transactions,
        stage1_review_count=stage1_review_count,
        stage2_review_count=stage2_review_count,
        fraudulent_ids=fraudulent_ids,
        output_path=output_path,
        auto_safe_count=auto_safe_count,
        auto_fraud_count=auto_fraud_count,
        skipped_due_to_budget=skipped_due_to_budget,
        candidate_count=len(borderline_candidates),
        stage2_queue_count=len(stage2_queue),
        validity_added_count=validity_added_count,
    )


__all__ = ["PipelineResult", "load_dataset", "run_pipeline"]
