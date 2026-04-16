SYSTEM_PROMPT = (
    "You are an autonomous fraud detection agent. Decide if the transaction is "
    "fraudulent using only high-signal evidence: phishing proximity, unusual "
    "counterparty behavior, abnormal amount, unusual channel, and travel or "
    "location inconsistency. Treat recurring salary, rent, and stable household "
    "payments as likely legitimate unless strong contrary evidence exists. "
    'Respond with strictly JSON: {"is_fraud": true/false, "confidence": 0-1, "reason": "..."}'
)


def build_analysis_prompt(context_string: str) -> str:
    return (
        "Review this borderline fraud case.\n"
        "Prioritize precision over recall.\n"
        "If evidence is weak or routine, return is_fraud false with low confidence.\n"
        "Return only the required JSON object.\n\n"
        f"{context_string}"
    )


__all__ = ["SYSTEM_PROMPT", "build_analysis_prompt"]
