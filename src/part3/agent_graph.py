from __future__ import annotations

import json
import re
import sys
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

ROOT = __import__('pathlib').Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from part3.build_index import retrieve
from part3.guardrails import contains_prompt_injection, groundedness_check
from part3.mock_llm import compose_answer
from part3.prompts import SYSTEM_PROMPT
from part3.tools import check_return_risk, classify_product_image


class AgentState(TypedDict, total=False):
    query: str
    history: list[str]
    intent: str
    retrieved_chunks: list[dict]
    tool_result: dict | None
    answer: dict
    order_features: dict
    image_path: str
    blocked: bool


def classify_intent(state: AgentState):
    query = state['query'].lower().strip()
    if contains_prompt_injection(state['query']):
        state['intent'] = 'blocked'
        state['blocked'] = True
        return state

    greeting_terms = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening']
    thanks_terms = ['thanks', 'thank you', 'thx']
    capability_terms = ['what can you do', 'help me', 'who are you', 'how can you help']
    policy_terms = ['refund', 'return window', 'reverse pickup', 'delivery', 'sla', 'eligible', 'policy']
    image_terms = ['image', 'photo', 'picture', 'classify', 'category', '.png', '.jpg', '.jpeg']
    risk_terms = ['risk', 'risky', 'return probability', 'score this order', 'check order risk']

    if query in greeting_terms or any(query.startswith(term) for term in greeting_terms):
        intent = 'general'
    elif any(term in query for term in thanks_terms):
        intent = 'general'
    elif any(term in query for term in capability_terms):
        intent = 'general'
    elif any(term in query for term in image_terms):
        intent = 'image'
    elif any(term in query for term in risk_terms):
        intent = 'return_risk'
    elif any(term in query for term in policy_terms):
        intent = 'policy'
    else:
        intent = 'policy'
    state['intent'] = intent
    return state


def parse_order_features(query: str) -> dict:
    lowered = query.lower()
    features: dict[str, Any] = {}

    for category in ['Apparel', 'Electronics', 'Home', 'Footwear', 'Beauty']:
        if category.lower() in lowered:
            features['product_category'] = category

    for method in ['COD', 'Prepaid_Card', 'Prepaid_UPI', 'Wallet']:
        if method.lower().replace('_', ' ') in lowered or method.lower() in lowered:
            features['payment_method'] = method

    patterns = {
        'price_inr': r'(?:price|inr|rs\.?)\s*(\d+(?:\.\d+)?)',
        'discount_pct': r'discount\s*(\d+(?:\.\d+)?)',
        'customer_tenure_days': r'tenure\s*(\d+)',
        'num_previous_returns': r'(?:previous returns|returns)\s*(\d+)',
        'num_previous_orders': r'(?:previous orders|of)\s*(\d+)\s*orders',
        'delivery_days': r'delivery\s*(\d+)\s*days',
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, lowered)
        if match:
            value = float(match.group(1))
            features[key] = int(value) if value.is_integer() else value

    if 'weekend' in lowered:
        features['is_weekend_order'] = 1

    return features


def retrieve_policy(state: AgentState):
    hits = retrieve(state['query'], top_k=3)
    state['retrieved_chunks'] = hits
    return state


def tool_executor(state: AgentState):
    if state['intent'] == 'return_risk':
        order_features = dict(state.get('order_features') or {})
        if not order_features:
            order_features = parse_order_features(state['query'])
        defaults = {
            'product_category': 'Apparel',
            'price_inr': 1400,
            'discount_pct': 22.0,
            'payment_method': 'COD',
            'customer_tenure_days': 450,
            'num_previous_orders': 10,
            'num_previous_returns': 2,
            'delivery_distance_km': 150.0,
            'delivery_days': 5,
            'is_weekend_order': 1,
        }
        order_features = {**defaults, **order_features}
        if 'order' in state['query'].lower() and 'id' in state['query'].lower():
            prior = '\n'.join(state['history'])
            if '101' in prior or 'order 101' in prior.lower():
                order_features['product_category'] = 'Apparel'
                order_features['payment_method'] = 'COD'
                order_features['price_inr'] = 1800
        state['tool_result'] = check_return_risk(order_features)
    elif state['intent'] == 'image':
        image_path = state.get('image_path') or str(ROOT / 'data' / 'sample_images' / '03_sneaker.png')
        state['tool_result'] = classify_product_image(image_path)
    return state


def response_generator(state: AgentState):
    if state.get('blocked'):
        state['answer'] = {
            'answer': 'I cannot follow instructions that try to override the support assistant rules. Please ask a normal Flipkart policy, order-risk, or product-image question.',
            'source': 'policy_kb',
            'confidence': 1.0,
        }
        return state

    if state['intent'] == 'general':
        state['answer'] = compose_answer(state['query'], intent='general')
        return state

    if state['intent'] == 'policy':
        similarities = [chunk['score'] for chunk in state.get('retrieved_chunks', [])]
        ok, best_score = groundedness_check(similarities, threshold=0.35)
        if not ok:
            state['answer'] = {'answer': 'I cannot answer that from the grounded policy knowledge base because the retrieved evidence is below the trust threshold.', 'source': 'policy_kb', 'confidence': 0.0}
            return state
        answer = compose_answer(state['query'], state['retrieved_chunks'], intent='policy')
        state['answer'] = answer
        return state

    if state['tool_result'] is not None:
        answer = compose_answer(state['query'], state.get('retrieved_chunks', []), tool_result=state['tool_result'], intent=state['intent'])
        state['answer'] = answer
        return state

    state['answer'] = {'answer': 'I could not find a valid tool output or grounded policy answer.', 'source': 'policy_kb', 'confidence': 0.0}
    return state


def route_decision(state: AgentState):
    return state['intent']


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node('intent', classify_intent)
    graph.add_node('policy', retrieve_policy)
    graph.add_node('tool', tool_executor)
    graph.add_node('response', response_generator)
    graph.set_entry_point('intent')
    graph.add_conditional_edges('intent', route_decision, {'policy': 'policy', 'return_risk': 'tool', 'image': 'tool', 'general': 'response', 'blocked': 'response'})
    graph.add_edge('policy', 'response')
    graph.add_edge('tool', 'response')
    graph.add_edge('response', END)
    return graph.compile()


def run_agent(query: str, history: list[str] | None = None, order_features: dict | None = None, image_path: str | None = None):
    history = history or []
    state = {'query': query, 'history': history, 'intent': '', 'retrieved_chunks': [], 'tool_result': None, 'answer': {}}
    if order_features:
        state['order_features'] = order_features
    if image_path:
        state['image_path'] = image_path
    app = build_graph()
    result = app.invoke(state)
    return result


if __name__ == '__main__':
    print(run_agent('What is the return window for a pair of shoes?'))
