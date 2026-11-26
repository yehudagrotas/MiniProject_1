from pathlib import Path

import pandas as pd


def load_laptop_data() -> pd.DataFrame:
    file_path = "figures/laptop_price_dataset.csv"
    return pd.read_csv(file_path)    


laptop_data = load_laptop_data()
print(f"Loaded {laptop_data.shape[0]} rows and {laptop_data.shape[1]} columns.")
print(laptop_data.head())


# Separate numerical and categorical columns using a simple loop
numerical_cols = []
categorical_cols = []

for col in laptop_data.columns:
    if laptop_data[col].dtype == "object":
        categorical_cols.append(col)
    else:
        numerical_cols.append(col)

print("\nNumerical columns:", numerical_cols)
print("Categorical columns:", categorical_cols)

# Check for missing values
print("\nMissing values per column:")
print(laptop_data.isnull().sum())

# Check for exact duplicates and near-duplicates (same specs, different price)
exact_duplicates = laptop_data.duplicated().sum()
print("\nExact duplicate rows:", exact_duplicates)

feature_cols = []
for col in laptop_data.columns:
    if col != "Price (Euro)":
        feature_cols.append(col)

same_specs_diff_price = laptop_data.duplicated(subset=feature_cols).sum()
print("Rows with identical specs but different prices:", same_specs_diff_price)

# Summary statistics for numerical columns (check ranges and plausibility)
print("\nSummary statistics for numerical columns:")
print(laptop_data.describe())

# Check unique counts and potential inconsistencies in categorical columns
print("\nUnique values in each categorical column:")
for col in categorical_cols:
    unique_count = laptop_data[col].nunique()
    print(col, "->", unique_count, "unique values")

# Check for double spaces in text columns
print("\nChecking for double spaces in text columns:")
for col in categorical_cols:
    double_space_count = laptop_data[col].str.contains("  ", regex=False).sum()
    if double_space_count > 0:
        print(col, "has", double_space_count, "rows with double spaces")

# Check for case inconsistencies in Product names
exact_products = laptop_data["Product"].nunique()
lower_products = laptop_data["Product"].str.lower().str.strip().nunique()
print("\nUnique Product names (exact):", exact_products)
print("Unique Product names (lowercase):", lower_products)



# Problems discovered:
"""

1. Duplicate Specs (Excluding Price):
   - Focus: Examine the 24 near-duplicate listings to understand the price variance for identical configurations (e.g., retailer differences, promotions, or unrecorded attributes like warranty/color).
   - Action: Retain them during exploratory analysis while noting the within-spec price spread.

2. Parsing Memory and ScreenResolution:
   - Focus: Clean formatting artifacts (double spaces, 1.0TB -> 1TB) and extract structured features from raw text.
   - Action: Convert Memory into numerical storage capacity in [GB] and binary/categorical indicators for storage type (SSD, HDD, Flash Storage, Hybrid). Extract binary flags (Is_Touchscreen, Is_IPS) and pixel resolution (Width, Height) from ScreenResolution.

3. Standardizing Category Names:
   - Focus: Resolve inconsistent labels that fragment identical groups.
   - Action: Unify Mac OS X and macOS in OpSys, and normalize text casing in Product if grouping by model name.

4. Retaining Valid Outliers & Rare Categories:
   - Focus: Verify that extreme observations represent real products rather than data-entry errors (e.g., Razer Blade Pro at 6,099 [EUR], Asus ROG G701VO with 64 [GB] RAM, Lenovo Yoga Book at 0.69 [kg], and Samsung Chromebook Plus with a Samsung/ARM chip).
   - Action: Keep all of these observations intact to preserve true market representation, while accounting for right-skewness in prices and single-row categories during statistical modeling.
"""

# Part B

# ==========================================
# PART 1: Standardize Operating System (OpSys)
# ==========================================
opsys_mapping = {
    "Windows 10": "Windows",
    "Windows 7": "Windows",
    "Windows 10 S": "Windows",
    "macOS": "macOS",
    "Mac OS X": "macOS",
    "Linux": "Linux",
    "Chrome OS": "Chrome OS",
    "Android": "Android",
    "No OS": "No OS"
}

laptop_data["OpSys_Clean"] = laptop_data["OpSys"].map(opsys_mapping)

# Validate OpSys_Clean
print("=== Validation: OpSys_Clean ===")
print("Missing values after mapping:", laptop_data["OpSys_Clean"].isnull().sum())
print("\nCross-tabulation (Original OpSys vs. OpSys_Clean):")
print(pd.crosstab(laptop_data["OpSys"], laptop_data["OpSys_Clean"]))

# ==========================================
# PART 2: Construct 'Storage type' from 'Memory'
# ==========================================
storage_types = []

for mem in laptop_data["Memory"]:
    found_types = []

    if "SSD" in mem:
        found_types.append("SSD")
    if "HDD" in mem:
        found_types.append("HDD")
    if "Flash Storage" in mem:
        found_types.append("Flash Storage")
    if "Hybrid" in mem:
        found_types.append("Hybrid")

    if len(found_types) == 0:
        storage_types.append("Unknown")
    else:
        storage_types.append(" + ".join(found_types))

laptop_data["Storage type"] = storage_types

# Validate Storage type
print("\n=== Validation: Storage type ===")
print("Missing values:", laptop_data["Storage type"].isnull().sum())
print("Unknown values:", (laptop_data["Storage type"] == "Unknown").sum())

print("\nValue counts of Storage type:")
print(laptop_data["Storage type"].value_counts())

# Cross-check every unique Memory value against its assigned Storage type
print("\nAll unique Memory values vs. assigned Storage type:")
check_table = laptop_data[["Memory", "Storage type"]].drop_duplicates().sort_values(by=["Storage type", "Memory"])
print(check_table.to_string(index=False))