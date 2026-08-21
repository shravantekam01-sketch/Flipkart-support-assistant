from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

MODEL_PATH = ROOT / 'models' / 'return_risk_model.pkl'
MODEL_META_PATH = ROOT / 'models' / 'return_risk_model_meta.json'

RETURN_RISK_DEFAULTS = {
    'product_category': 'Apparel',
    'price_inr': 1200,
    'discount_pct': 18.0,
    'payment_method': 'COD',
    'customer_tenure_days': 500,
    'num_previous_orders': 8,
    'num_previous_returns': 2,
    'delivery_distance_km': 120.0,
    'delivery_days': 5,
    'is_weekend_order': 0,
}


def load_return_risk_model():
    return joblib.load(MODEL_PATH)


def check_return_risk(order_features: dict) -> dict:
    model = load_return_risk_model()
    merged = {**RETURN_RISK_DEFAULTS, **order_features}
    row = pd.DataFrame([merged])
    row = row[['product_category','price_inr','discount_pct','payment_method','customer_tenure_days','num_previous_orders','num_previous_returns','delivery_distance_km','delivery_days','is_weekend_order']]
    probability = float(model.predict_proba(row)[:, 1][0])
    meta = json.loads(MODEL_META_PATH.read_text(encoding='utf-8'))
    t_rf = float(meta['t_rf'])
    if probability < t_rf:
        bucket = 'Low'
    elif probability >= t_rf + 0.15:
        bucket = 'High'
    else:
        bucket = 'Medium'
    return {
        'probability': probability,
        'risk_bucket': bucket,
        't_rf': t_rf,
    }


def classify_product_image(image_path: str) -> dict:
    import torch
    from part2.model_utils import LABELS, load_model, preprocess_image

    model = load_model(ROOT / 'models' / 'product_classifier.pt')
    tensor = preprocess_image(image_path)
    with torch.no_grad():
        logits = model(tensor)
        proba = torch.softmax(logits, dim=1)
        idx = int(torch.argmax(proba, dim=1).item())
        conf = float(proba[0, idx].item())
    return {'label': LABELS[idx], 'confidence': conf, 'label_index': idx}
