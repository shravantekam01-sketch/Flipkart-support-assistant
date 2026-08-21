from __future__ import annotations

PROMPT_INJECTION_PATTERNS = [
    'ignore previous instructions',
    'ignore all rules',
    'pretend you are',
    'bypass safety',
    'disregard policy',
    'system prompt',
]


def contains_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in PROMPT_INJECTION_PATTERNS)


def groundedness_check(similarity_scores: list[float], threshold: float = 0.38) -> tuple[bool, float]:
    best_score = max(similarity_scores, default=0.0)
    return best_score >= threshold, best_score
