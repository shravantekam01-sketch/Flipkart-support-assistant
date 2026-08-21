from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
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
            ('model', DummyClassifier(strategy='most_frequent')),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label=1)

    print(f'Baseline accuracy: {acc:.4f}')
    print(f'Baseline F1 (class 1): {f1:.4f}')
    print('Why this is misleading: the majority class dominates the dataset, so accuracy stays high even when the model predicts zero positives and misses the entire return class.')
    print('This is the classic high-accuracy, zero-recall trap. It highlights why a business-aligned metric like F1 on the returned=1 class matters more than overall accuracy.')


if __name__ == '__main__':
    main()
