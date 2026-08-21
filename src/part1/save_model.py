from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor


DATA_PATH = 'data/orders_dataset.csv'
MODEL_PATH = Path('models/return_risk_model.pkl')
MODEL_META_PATH = Path('models/return_risk_model_meta.json')


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=['returned'])
    y = df['returned']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ('preprocessor', build_preprocessor()),
            ('model', RandomForestClassifier(class_weight='balanced', max_depth=10, n_estimators=200, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    best_threshold = None
    best_f1 = -1.0
    for threshold in np.arange(0.10, 0.90 + 1e-6, 0.02):
        pred = (probabilities >= threshold).astype(int)
        score = f1_score(y_test, pred, pos_label=1)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    joblib.dump(pipeline, MODEL_PATH)
    MODEL_META_PATH.write_text(json.dumps({'t_rf': float(best_threshold), 'max_f1': float(best_f1)}), encoding='utf-8')

    print(f'Chosen Random Forest threshold t*_rf: {best_threshold:.4f}')
    print(f'Max F1 at this threshold: {best_f1:.4f}')
    print(f'Artifact saved to: {MODEL_PATH}')


if __name__ == '__main__':
    main()
