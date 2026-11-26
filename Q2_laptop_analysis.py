from pathlib import Path

import pandas as pd


def load_laptop_data() -> pd.DataFrame:
    csv_path = Path(__file__).resolve().parent / "figures" / "laptop_price_dataset .csv"
    return pd.read_csv(csv_path)


laptop_data = load_laptop_data()
print(f"Loaded {laptop_data.shape[0]} rows and {laptop_data.shape[1]} columns.")
print(laptop_data.head())