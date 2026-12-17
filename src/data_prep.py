from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/credit_risk_dataset.csv")
PROCESSED_PATH = Path("data/processed/credit_risk_clean.csv")
PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)


def clean_data() -> None:
    df = pd.read_csv(RAW_PATH)
    raw_rows = len(df)

    # 1. Remove exact duplicate applications
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Remove impossible demographic/employment outliers
    df = df[df["person_age"].between(18, 95)]
    df = df[df["person_emp_length"].isna() | (df["person_emp_length"] <= 60)]
    df = df[df["person_emp_length"].isna() | (df["person_emp_length"] <= df["person_age"] - 14)]

    # 3. Clean string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # 4. Engineer useful ratio feature
    df["income_to_loan"] = (df["person_income"] / df["loan_amnt"].replace(0, float("nan"))).round(2)

    df = df.reset_index(drop=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print(f"Raw rows: {raw_rows}")
    print(f"Clean rows saved: {len(df)} (removed {raw_rows - len(df)})")
    print(f"Default rate (loan_status=1): {df['loan_status'].mean():.3f}")
    print("Remaining missing values (handled in pipeline):")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "None")


if __name__ == "__main__":
    clean_data()
