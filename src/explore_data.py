from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"


def main():
    df = pd.read_csv(DATA_PATH)

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nCOLUMN NAMES")
    print(df.columns.tolist())

    print("\nFIRST 5 ROWS")
    print(df.head())

    print("\nDATA TYPES")
    print(df.dtypes)

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nDUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\nSTATISTICAL SUMMARY")
    print(df.describe())

    print("\nNUMBER OF UNIQUE CROP LABELS")
    print(df["label"].nunique())

    print("\nCROP COUNTS")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()