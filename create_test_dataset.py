import random
import numpy as np
import pandas as pd
from pathlib import Path

def generate_test_dataset(output_filename: str = "test_sample_dataset.csv"):
    np.random.seed(42)
    random.seed(42)

    n_rows = 500

    customer_ids = [f"CUST_{1000 + i}" for i in range(n_rows)]
    ages = np.random.randint(18, 70, size=n_rows).astype(float)
    # Add missing values in age
    ages[np.random.choice(n_rows, 35, replace=False)] = np.nan
    # Add outlier in age
    ages[5] = 195.0

    incomes = np.random.normal(55000, 15000, size=n_rows)
    incomes[np.random.choice(n_rows, 25, replace=False)] = np.nan

    credit_scores = np.random.randint(300, 850, size=n_rows)
    account_types = np.random.choice(['Savings', 'Checking', 'Investment', 'Premium'], size=n_rows)

    start_date = pd.Timestamp('2022-01-01')
    signup_dates = [start_date + pd.Timedelta(days=int(d)) for d in np.random.randint(0, 700, size=n_rows)]

    # Target variable: is_churn (0 or 1)
    is_churn = np.random.choice([0, 1], size=n_rows, p=[0.75, 0.25])

    # Target leakage feature: post_churn_refund_amount (only populated when is_churn == 1)
    post_churn_refund = np.where(is_churn == 1, np.random.uniform(50, 500, size=n_rows), 0.0)

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "age": ages,
        "annual_income": incomes,
        "credit_score": credit_scores,
        "account_type": account_types,
        "signup_date": signup_dates,
        "is_churn": is_churn,
        "post_churn_refund_amount": post_churn_refund
    })

    # Add 15 EXACT DUPLICATE ROWS to test Data Quality duplicate detection
    duplicate_rows = df.iloc[:15].copy()
    df_with_duplicates = pd.concat([df, duplicate_rows], ignore_index=True)

    file_path = Path(output_filename)
    df_with_duplicates.to_csv(file_path, index=False)
    print(f"Generated test dataset with {len(df_with_duplicates)} rows and deliberate duplicate rows at: {file_path.resolve()}")
    return file_path

if __name__ == "__main__":
    generate_test_dataset()
