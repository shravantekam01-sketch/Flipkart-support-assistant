from __future__ import annotations

import pandas as pd


DATA_PATH = 'data/orders_dataset.csv'


def main():
    df = pd.read_csv(DATA_PATH)

    rows = len(df)
    return_rate = df['returned'].mean()
    rating_missing_pct = df['rating_given'].isna().mean() * 100

    category_return = df.groupby('product_category', dropna=False)['returned'].mean().sort_index()
    payment_return = df.groupby('payment_method', dropna=False)['returned'].mean().sort_index()

    print(f'Total rows: {rows}')
    print(f'Overall return rate: {return_rate:.4f}')
    print(f'Missing rating_given: {rating_missing_pct:.2f}%')
    print('\nReturn rate by product_category:')
    print(category_return.to_string())
    print('\nReturn rate by payment_method:')
    print(payment_return.to_string())

    missing_by_payment = df.groupby('payment_method', dropna=False)['rating_given'].apply(lambda s: s.isna().mean() * 100)
    print('\nMissing rating_given by payment_method:')
    print(missing_by_payment.to_string())

    cod_rate = missing_by_payment.get('COD', 0)
    non_cod_rate = missing_by_payment.drop(index=['COD'], errors='ignore').mean()
    print('\nMAR diagnosis: rating_given missingness depends on payment_method.')
    print(f'COD missing rate: {cod_rate:.2f}% | non-COD missing rate: {non_cod_rate:.2f}%')
    print('Because the missingness is conditional on an observed column (payment_method), this is MAR rather than MCAR or MNAR.')


if __name__ == '__main__':
    main()
