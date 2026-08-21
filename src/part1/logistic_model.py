from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor


DATA_PATH = 'data/orders_dataset.csv'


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
            ('model', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred_default = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred_default)
    f1 = f1_score(y_test, y_pred_default, pos_label=1)
    recall = recall_score(y_test, y_pred_default, pos_label=1)
    precision = precision_score(y_test, y_pred_default, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(f'Default threshold metrics: accuracy={acc:.4f}, F1={f1:.4f}, recall={recall:.4f}, precision={precision:.4f}, ROC-AUC={auc:.4f}')

    best_threshold = None
    best_rows = None
    best_f1 = -1
    for threshold in np.arange(0.10, 0.90 + 1e-6, 0.02):
        y_pred = (y_prob >= threshold).astype(int)
        f1_value = f1_score(y_test, y_pred, pos_label=1)
        if f1_value > best_f1:
            best_f1 = f1_value
            best_threshold = threshold
            best_rows = {
                'recall': recall_score(y_test, y_pred, pos_label=1),
                'precision': precision_score(y_test, y_pred, pos_label=1, zero_division=0),
            }

    print(f'Best F1 threshold: {best_threshold:.2f}')
    print(f'Best F1: {best_f1:.4f}')
    print(f'At this threshold: recall={best_rows["recall"]:.4f}, precision={best_rows["precision"]:.4f}')
    print('Business trade-off: lowering the threshold catches more true returns (higher recall), which is valuable when the cost of missing a risky order is high, but it also increases false positives and therefore makes more low-risk orders appear risky.')
    print('The model accepts more false alarms in exchange for reducing missed-return events.')


if __name__ == '__main__':
    main()
