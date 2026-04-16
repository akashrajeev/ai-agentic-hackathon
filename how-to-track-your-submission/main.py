import os
import json
import re
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import ulid
from langfuse import Langfuse, observe
from langfuse.langchain import CallbackHandler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data_loader import Transaction
from pipeline import run_pipeline
from prompts import SYSTEM_PROMPT, build_analysis_prompt

load_dotenv()

stage1_model = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model=os.getenv("OPENROUTER_MODEL_STAGE1", "openai/gpt-4o-mini"),
    temperature=float(os.getenv("OPENROUTER_TEMPERATURE", "0")),
    max_tokens=int(os.getenv("OPENROUTER_MAX_TOKENS", "120")),
)

stage2_model = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model=os.getenv("OPENROUTER_MODEL_STAGE2", "openai/gpt-4.1-mini"),
    temperature=float(os.getenv("OPENROUTER_TEMPERATURE", "0")),
    max_tokens=int(os.getenv("OPENROUTER_MAX_TOKENS", "120")),
)

langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse")
)


def generate_session_id():
    team = os.getenv("TEAM_NAME", "tutorial").replace(" ", "-")
    return f"{team}-{ulid.new().str}"


def get_llm_client(stage: str):
    return stage1_model if stage == "stage1" else stage2_model


def invoke_langchain(model, prompt, langfuse_handler, session_id):
    messages = [HumanMessage(content=prompt)]
    response = model.invoke(messages, config={
        "callbacks": [langfuse_handler],
        "metadata": {"langfuse_session_id": session_id},
    })
    return response.content


@observe()
def run_llm_call(session_id, model, prompt):
    langfuse_handler = CallbackHandler()
    return invoke_langchain(model, prompt, langfuse_handler, session_id)


@observe(as_type="generation")
def analyze_transaction(transaction: Transaction, context_string: str, session_id: str, stage: str):
    client = get_llm_client(stage)
    langfuse_handler = CallbackHandler()
    prompt = build_analysis_prompt(context_string)
    response = client.invoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
        config={
            "callbacks": [langfuse_handler],
            "metadata": {
                "langfuse_session_id": session_id,
                "transaction_id": transaction.transaction_id,
                "sender_id": transaction.sender_id,
                "stage": stage,
            },
        },
    )
    return response.content


def parse_llm_json(raw_response: str) -> dict:
    try:
        data = json.loads(raw_response)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_response, re.DOTALL)
        if not match:
            return {"is_fraud": False, "confidence": 0, "reason": "invalid_json_response"}
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"is_fraud": False, "confidence": 0, "reason": "invalid_embedded_json"}

    if "confidence" not in data:
        data["confidence"] = 0.5
    return data


def main():
    session_id = generate_session_id()
    dataset_name = os.getenv("DATASET_NAME", "The Truman Show - train")
    dataset_dir = PROJECT_ROOT / "data" / dataset_name
    output_path = Path(__file__).resolve().parent / "output.txt"
    max_stage1 = int(os.getenv("MAX_LLM_STAGE1", "60"))
    max_stage2 = int(os.getenv("MAX_LLM_STAGE2", "15"))
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.8"))
    validity_min_fraud = int(os.getenv("VALIDITY_MIN_FRAUD", "0"))
    validity_risk_threshold = int(os.getenv("VALIDITY_RISK_THRESHOLD", "0"))
    emergency_min_fraud_output = int(os.getenv("EMERGENCY_MIN_FRAUD_OUTPUT", "0"))

    result = run_pipeline(
        dataset_dir=dataset_dir,
        analyze_stage1=lambda transaction, context_string: analyze_transaction(
            transaction, context_string, session_id, "stage1"
        ),
        analyze_stage2=lambda transaction, context_string: analyze_transaction(
            transaction, context_string, session_id, "stage2"
        ),
        parse_llm_json=parse_llm_json,
        output_path=output_path,
        max_stage1_reviews=max_stage1,
        max_stage2_reviews=max_stage2,
        confidence_threshold=confidence_threshold,
        validity_min_fraud=validity_min_fraud,
        validity_risk_threshold=validity_risk_threshold,
        emergency_min_fraud_output=emergency_min_fraud_output,
    )

    langfuse_client.flush()
    print(
        f"Loaded {len(result.transactions)} transactions | "
        f"triage flagged {len(result.flagged_transactions)} | "
        f"safe {len(result.safe_transactions)}"
    )
    print(f"\nSession: {session_id}")
    print(f"Auto-safe count: {result.auto_safe_count}")
    print(f"Auto-fraud count: {result.auto_fraud_count}")
    print(f"Candidates scored: {result.candidate_count}")
    print(f"Stage1 reviews used: {result.stage1_review_count}/{max_stage1}")
    print(f"Stage2 reviews used: {result.stage2_review_count}/{max_stage2}")
    print(f"Stage2 queue size: {result.stage2_queue_count}")
    print(f"Validity-added IDs: {result.validity_added_count}")
    print(f"Skipped due to budget: {result.skipped_due_to_budget}")
    print(f"Fraudulent IDs written: {len(result.fraudulent_ids)}")
    print(f"Output file: {result.output_path}")
    print("Check the Langfuse dashboard to verify (may take a few minutes to update).")


if __name__ == "__main__":
    main()
