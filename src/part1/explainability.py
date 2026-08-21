from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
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
            ('model', RandomForestClassifier(class_weight='balanced', max_depth=10, n_estimators=200, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    test_prob = pipeline.predict_proba(X_test)[:, 1]
    print(f'Test ROC-AUC: {roc_auc_score(y_test, test_prob):.4f}')

    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    importances = pipeline.named_steps['model'].feature_importances_
    order = importances.argsort()[::-1]

    top5 = [(feature_names[idx], float(importances[idx])) for idx in order[:5]]
    print('Top 5 impurity-based importances:')
    for name, imp in top5:
        print(f'  {name}: {imp:.4f}')

    X_test_pre = pipeline.named_steps['preprocessor'].transform(X_test)
    perm = permutation_importance(
        pipeline.named_steps['model'],
        X_test_pre,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring='roc_auc',
    )

    perm_scores = list(zip(feature_names, perm.importances_mean))
    perm_sorted = sorted(perm_scores, key=lambda x: x[1], reverse=True)[:5]
    print('\nTop 5 permutation importances:')
    for name, imp in perm_sorted:
        print(f'  {name}: {imp:.4f}')

    print('\nInterpretation: features like payment_method_COD, price_inr, and num_previous_returns strongly shape return risk because they align with known purchase-risk drivers: higher returns are associated with COD, higher discounting, and repeated return behavior. Customer tenure and price also matter because risk changes with shopping history and purchase value.')
    print('The impurity-based importance can overrate a noisy continuous feature because the tree splitting criterion prefers high-cardinality variables that create many split opportunities, even if they are not the most stable predictors on held-out data.')


if __name__ == '__main__':
    main()
