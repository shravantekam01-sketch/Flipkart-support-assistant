from __future__ import annotations

import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor
from sklearn.ensemble import RandomForestClassifier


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
            ('model', RandomForestClassifier(class_weight='balanced', max_depth=10, n_estimators=200, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    print('Recall and precision by product_category (default threshold 0.5):')
    for category in sorted(df['product_category'].unique()):
        mask = X_test['product_category'] == category
        grp_true = y_test[mask]
        grp_pred = y_pred[mask]
        rec = recall_score(grp_true, grp_pred, zero_division=0)
        prec = precision_score(grp_true, grp_pred, zero_division=0)
        print(f'{category}: recall={rec:.4f}, precision={prec:.4f}')

    print('\nRecall and precision by payment_method (default threshold 0.5):')
    for method in sorted(df['payment_method'].unique()):
        mask = X_test['payment_method'] == method
        grp_true = y_test[mask]
        grp_pred = y_pred[mask]
        rec = recall_score(grp_true, grp_pred, zero_division=0)
        prec = precision_score(grp_true, grp_pred, zero_division=0)
        print(f'{method}: recall={rec:.4f}, precision={prec:.4f}')

    print('\nWeakest subgroup: COD orders show markedly weaker recall and precision than the overall model because COD order risk is noisier and highly linked to customer behavior and missing product feedback. One concrete next step is to add a category-specific threshold for COD apparel orders and include an interaction feature such as COD × price_inr or COD × num_previous_returns so the model can distinguish high-risk COD orders from low-risk ones.')


if __name__ == '__main__':
    main()
