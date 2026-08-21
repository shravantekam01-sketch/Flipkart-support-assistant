from __future__ import annotations

from typing import Any


def compose_answer(question: str, retrieved_chunks: list[dict] | None = None, tool_result: dict | None = None, intent: str = 'policy') -> dict:
    if intent == 'general':
        lowered = question.lower().strip()
        if lowered in {'hi', 'hello', 'hey'} or lowered.startswith(('hi ', 'hello ', 'hey ')):
            return {
                'answer': 'Hello! Ask me about Flipkart policy, order return risk, or product image category.',
                'source': 'policy_kb',
                'confidence': 1.0,
            }
        if 'thank' in lowered or lowered == 'thx':
            return {
                'answer': 'You are welcome. I can help with policy, return risk, or image category.',
                'source': 'policy_kb',
                'confidence': 1.0,
            }
        if 'what can you do' in lowered or 'help' in lowered or 'who are you' in lowered:
            return {
                'answer': 'I answer policy questions, score return risk with Part 1, and classify product images with Part 2.',
                'source': 'policy_kb',
                'confidence': 1.0,
            }
        return {
            'answer': 'I can help with refunds, returns, delivery SLA, reverse pickup, return risk, or image category.',
            'source': 'policy_kb',
            'confidence': 0.8,
        }

    if tool_result is not None:
        if 'probability' in tool_result:
            bucket = tool_result['risk_bucket']
            probability = tool_result['probability']
            answer = (
                f'Return probability is {probability:.2%}. Risk bucket: {bucket}.'
            )
            return {'answer': answer, 'source': 'return_risk_tool', 'confidence': 0.87}
        if 'label' in tool_result:
            label = tool_result['label']
            confidence = tool_result['confidence']
            answer = f'Predicted category: {label}. Confidence: {confidence:.2%}.'
            return {'answer': answer, 'source': 'image_classifier_tool', 'confidence': round(confidence, 3)}

    if retrieved_chunks:
        top_chunk = retrieved_chunks[0]
        answer = top_chunk["text"]
        return {'answer': answer, 'source': 'policy_kb', 'confidence': round(float(top_chunk.get('score', 0.0)), 3)}

    return {'answer': 'I cannot answer that from the grounded policy knowledge base.', 'source': 'policy_kb', 'confidence': 0.0}
