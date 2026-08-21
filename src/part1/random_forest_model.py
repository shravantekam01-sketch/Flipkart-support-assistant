from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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
            ('model', RandomForestClassifier(class_weight='balanced', random_state=42)),
        ]
    )

    param_grid = {
        'model__n_estimators': [100, 200],
        'model__max_depth': [6, 10, None],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_prob)

    print(f'Best parameters: {grid.best_params_}')
    print(f'Best CV ROC-AUC: {grid.best_score_:.4f}')
    print(f'Test-set ROC-AUC: {test_auc:.4f}')


if __name__ == '__main__':
    main()
