import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

# Part 3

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

# ==========================================
# QUESTION 1: RAM vs. Laptop Price
# ==========================================

"""
QUESTION 1: How strongly does RAM capacity relate to laptop price?

1. Why it is interesting:
   RAM is one of the main hardware specs buyers compare. Testing how strongly RAM
   drives price—and whether price jumps evenly across tiers—shows how much memory
   matters compared to other components.

2. Relevant variables and observations:
   Variables: RAM (GB) and Price (Euro).
   Observations: All 1,275 laptops (noting that 24 [GB] has only 3 laptops and
   64 [GB] has 1 laptop, so those tiers are interpreted cautiously).

3. Analytical method:
   Pearson and Spearman correlation coefficients, plus grouped summary statistics
   (count, mean, median, standard deviation) for each RAM tier.

4. Visualization:
   Scatter plot of RAM [GB] vs. Price [EUR] overlaid with a red line connecting
   the median price of each RAM tier.

5. Interpretation:
   There is a strong positive relationship (Pearson r = 0.7403, Spearman rho = 0.7642).
   Median price rises at every tier, roughly doubling from 4 [GB] (498 [EUR]) to
   8 [GB] (1,099 [EUR]), and climbing to 16 [GB] (1,895 [EUR]) and 32 [GB] (3,147 [EUR]).
   Price spread also widens sharply at higher RAM tiers, showing that at high memory
   levels, other factors like GPU and brand heavily influence price.
"""

print("=== Q1: RAM vs. Price ===")
pearson_r = laptop_data["RAM (GB)"].corr(laptop_data["Price (Euro)"], method="pearson")
spearman_r = laptop_data["RAM (GB)"].corr(laptop_data["Price (Euro)"], method="spearman")
print("Pearson r:", round(pearson_r, 4))
print("Spearman rho:", round(spearman_r, 4))

ram_summary = laptop_data.groupby("RAM (GB)")["Price (Euro)"].agg(["count", "mean", "median", "std", "min", "max"])
print(ram_summary.round(2))

# Plot Q1: Scatter plot with median trend line
plt.figure(figsize=(8, 4.8))
plt.scatter(laptop_data["RAM (GB)"], laptop_data["Price (Euro)"], alpha=0.35, color="#4C72B0", label="Individual laptops")

ram_medians = laptop_data.groupby("RAM (GB)")["Price (Euro)"].median()
plt.plot(ram_medians.index, ram_medians.values, color="#D62728", marker="o", linewidth=2, label="Median price per RAM tier")

plt.title("Q1: Laptop Price vs. RAM Capacity")
plt.xlabel("RAM [GB]")
plt.ylabel("Price [EUR]")
plt.xticks([2, 4, 8, 12, 16, 24, 32, 64])
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# QUESTION 2: Storage Type vs. Laptop Price
# ==========================================

"""
QUESTION 2: How do laptop price distributions differ across main storage types?

1. Why it is interesting:
   After extracting 'Storage type' from raw text, comparing prices across storage
   technologies shows how modern drives (SSD and dual-drive setups) separate budget
   laptops from mid-range and premium models.

2. Relevant variables and observations:
   Variables: Storage type and Price (Euro).
   Observations: The 4 major storage types with n >= 70 (SSD: 635, HDD: 359,
   SSD + HDD: 200, Flash Storage: 70), covering 1,264 of 1,275 rows (99.1%).
   Rare types (Hybrid: 8, SSD + Hybrid: 2, HDD + Flash Storage: 1) are excluded
   from the boxplot due to tiny sample sizes.

3. Analytical method:
   Grouped descriptive statistics (count, mean, median, std, min, max) and
   side-by-side distribution comparison.

4. Visualization:
   Boxplot comparing Price [EUR] distributions across the 4 main storage types.

5. Interpretation:
   A clear price hierarchy appears: SSD + HDD (median 1,397.50 [EUR]) >
   SSD (1,197.00 [EUR]) > HDD (598.00 [EUR]) > Flash Storage (344.00 [EUR]).
   Laptops with an SSD have a median price more than twice as high as HDD-only
   laptops. Flash Storage has the lowest median (budget Chromebooks/Netbooks),
   but a high upper tail (up to 2,139.97 [EUR]) driven by Apple MacBooks.
"""


print("\n=== Q2: Storage Type vs. Price ===")
storage_summary = laptop_data.groupby("Storage type")["Price (Euro)"].agg(["count", "mean", "median", "std", "min", "max"])
print(storage_summary.sort_values(by="median", ascending=False).round(2))

# Focus boxplot on the 4 main storage types (n >= 70)
main_storage = ["Flash Storage", "HDD", "SSD", "SSD + HDD"]
data_to_plot = []
for st in main_storage:
    prices = laptop_data[laptop_data["Storage type"] == st]["Price (Euro)"].values
    data_to_plot.append(prices)

plt.figure(figsize=(8, 4.8))
plt.boxplot(data_to_plot, tick_labels=main_storage, patch_artist=True)
plt.title("Q2: Laptop Price Distribution by Main Storage Type")
plt.xlabel("Storage Type")
plt.ylabel("Price [EUR]")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# ==========================================
# QUESTION 3: Weight, TypeName, Price & Outliers
# ==========================================

"""
QUESTION 3: How do weight and laptop category (TypeName) jointly relate to price,
and which observations stand out as unusual?

1. Why it is interesting:
   Weight alone can be misleading: light laptops can be cheap Netbooks or luxury
   Ultrabooks, while heavy laptops can be budget Notebooks or flagship Gaming rigs.
   Combining weight with TypeName reveals opposing market segments and outliers.

2. Relevant variables and observations:
   Variables: Weight (kg), TypeName, and Price (Euro), plus Company, Product, and
   RAM (GB) to inspect flagged outliers.
   Observations: All 1,275 laptops.

3. Analytical method:
   Overall vs. within-category correlations between Weight (kg) and Price (Euro),
   grouped medians by TypeName, and the IQR outlier rule (Q3 + 1.5 * IQR).

4. Visualization:
   Scatter plot of Weight [kg] vs. Price [EUR] colored by TypeName, with a dashed
   horizontal line at the IQR outlier threshold (2,827.75 [EUR]).

5. Interpretation:
   Overall, weight correlates weakly with price (Pearson r = 0.2119, Spearman rho = -0.0250),
   because two opposite premiums cancel out: Ultrabooks are light (median 1.30 [kg])
   and expensive (median 1,499 [EUR], within-group r = -0.18), while Gaming (median
   2.70 [kg], r = +0.53) and Workstation (median 2.31 [kg], r = +0.39) laptops are
   heavy and expensive. The IQR rule flags 28 high-price outliers above 2,827.75 [EUR],
   mostly legitimate flagship Gaming/Workstation models (e.g., Razer Blade Pro at
   6,099 [EUR]). One unusual case is the Lenovo Thinkpad P51 (4,899 [EUR], 32 [GB] RAM),
   which is labeled 'Notebook' despite clearly being a Workstation.
"""


print("\n=== Q3: Weight, TypeName, and Price ===")
type_summary = laptop_data.groupby("TypeName").agg(
    count=("Price (Euro)", "count"),
    median_weight=("Weight (kg)", "median"),
    mean_price=("Price (Euro)", "mean"),
    median_price=("Price (Euro)", "median")
)
print(type_summary.sort_values(by="median_price", ascending=False).round(2))

overall_r = laptop_data["Weight (kg)"].corr(laptop_data["Price (Euro)"], method="pearson")
overall_rho = laptop_data["Weight (kg)"].corr(laptop_data["Price (Euro)"], method="spearman")
print("\nOverall Weight vs. Price - Pearson r:", round(overall_r, 4), "| Spearman rho:", round(overall_rho, 4))

for category in ["Gaming", "Workstation", "Ultrabook", "Notebook"]:
    subset = laptop_data[laptop_data["TypeName"] == category]
    cat_r = subset["Weight (kg)"].corr(subset["Price (Euro)"])
    print("Weight vs. Price within", category, "-> r =", round(cat_r, 4))

# Identify high-price outliers using the IQR rule
q1 = laptop_data["Price (Euro)"].quantile(0.25)
q3 = laptop_data["Price (Euro)"].quantile(0.75)
upper_fence = q3 + 1.5 * (q3 - q1)
outliers = laptop_data[laptop_data["Price (Euro)"] > upper_fence].sort_values(by="Price (Euro)", ascending=False)

print("\nIQR Upper Fence:", round(upper_fence, 2), "EUR")
print("Number of high-price outliers:", len(outliers))
print(outliers[["Company", "Product", "TypeName", "RAM (GB)", "Weight (kg)", "Price (Euro)"]].head(5))

# Plot Q3: Scatter plot of Weight vs. Price colored by TypeName
plt.figure(figsize=(8.5, 5.2))
for category in laptop_data["TypeName"].unique():
    subset = laptop_data[laptop_data["TypeName"] == category]
    plt.scatter(subset["Weight (kg)"], subset["Price (Euro)"], alpha=0.6, s=28, label=category)

plt.axhline(upper_fence, color="black", linestyle="--", linewidth=1.2, label="IQR Outlier Fence")
plt.title("Q3: Weight vs. Price Across Laptop Categories & Outliers")
plt.xlabel("Weight [kg]")
plt.ylabel("Price [EUR]")
plt.grid(True, linestyle="--", alpha=0.35)
plt.legend(loc="upper left", ncol=2, fontsize=8.5)
plt.tight_layout()
plt.show()

# Part D

# Identify outliers using the IQR method for Price, Weight, and RAM
columns_to_check = ["Price (Euro)", "Weight (kg)", "RAM (GB)"]

for col in columns_to_check:
    q1 = laptop_data[col].quantile(0.25)
    q3 = laptop_data[col].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    high_outliers = laptop_data[laptop_data[col] > upper_fence]
    low_outliers = laptop_data[laptop_data[col] < lower_fence]

    print("Column:", col)
    print("  Q1:", round(q1, 2), "| Q3:", round(q3, 2), "| Upper Fence:", round(upper_fence, 2))
    print("  Low outliers:", len(low_outliers), "| High outliers:", len(high_outliers))

# Compare results BEFORE and AFTER excluding high-price outliers
q1_price = laptop_data["Price (Euro)"].quantile(0.25)
q3_price = laptop_data["Price (Euro)"].quantile(0.75)
upper_price_fence = q3_price + 1.5 * (q3_price - q1_price)

laptop_data_no_outliers = laptop_data[laptop_data["Price (Euro)"] <= upper_price_fence]

print("\n=== BEFORE vs. AFTER EXCLUDING PRICE OUTLIERS ===")
print("Row count:", len(laptop_data), "->", len(laptop_data_no_outliers))

# Mean, Median, and Standard Deviation
print("Mean Price [EUR]:  ", round(laptop_data["Price (Euro)"].mean(), 2), "->", round(laptop_data_no_outliers["Price (Euro)"].mean(), 2))
print("Median Price [EUR]:", round(laptop_data["Price (Euro)"].median(), 2), "->", round(laptop_data_no_outliers["Price (Euro)"].median(), 2))
print("Std Dev [EUR]:     ", round(laptop_data["Price (Euro)"].std(), 2), "->", round(laptop_data_no_outliers["Price (Euro)"].std(), 2))

# Correlations between RAM and Price
pearson_before = laptop_data["RAM (GB)"].corr(laptop_data["Price (Euro)"], method="pearson")
pearson_after = laptop_data_no_outliers["RAM (GB)"].corr(laptop_data_no_outliers["Price (Euro)"], method="pearson")

spearman_before = laptop_data["RAM (GB)"].corr(laptop_data["Price (Euro)"], method="spearman")
spearman_after = laptop_data_no_outliers["RAM (GB)"].corr(laptop_data_no_outliers["Price (Euro)"], method="spearman")

print("Pearson r (RAM vs. Price):  ", round(pearson_before, 4), "->", round(pearson_after, 4))
print("Spearman rho (RAM vs. Price):", round(spearman_before, 4), "->", round(spearman_after, 4))

# Simple Linear Regression: Price = slope * RAM + intercept
slope_before, intercept_before = np.polyfit(laptop_data["RAM (GB)"], laptop_data["Price (Euro)"], 1)
slope_after, intercept_after = np.polyfit(laptop_data_no_outliers["RAM (GB)"], laptop_data_no_outliers["Price (Euro)"], 1)

print("Regression (Before): Price =", round(slope_before, 2), "* RAM +", round(intercept_before, 2))
print("Regression (After):  Price =", round(slope_after, 2), "* RAM +", round(intercept_after, 2))

"""
Decision on Outliers:
We do NOT remove the 28 high-price outliers (> 2,827.75 [EUR]) because they represent
real flagship Gaming and Workstation laptops, not data-entry errors. Removing them
reduces the mean price by 4.68% and the standard deviation by 14.52%, while the median
(-1.21%) and Spearman correlation (-0.0112) remain very stable. We keep all rows and
use robust statistics alongside sensitivity checks.
"""

# Part E

"""============================================================
ANALYTICAL REPORT: LAPTOP PRICING STRUCTURE & HARDWARE RELATIONSHIPS
============================================================

1. WHAT WE OBSERVED
-------------------
Across 1,275 laptop listings (15 variables, 0 missing values, 0 exact duplicates),
prices are right-skewed, ranging from 174.00 [EUR] to 6,099.00 [EUR], with a mean
of 1,134.97 [EUR], a median of 989.00 [EUR], and a standard deviation of 700.75 [EUR].

- RAM and Price (Figure 1: q1_ram_vs_price.png):
  RAM capacity and price show a strong positive association (Pearson r = 0.7403,
  Spearman rho = 0.7642). Median price rises at every tier: 498.00 [EUR] at 4 [GB],
  1,099.00 [EUR] at 8 [GB], 1,895.00 [EUR] at 16 [GB], and 3,147.37 [EUR] at 32 [GB].
  Within-tier price spread also widens sharply (std rises from 55.10 [EUR] at 2 [GB]
  to 1,161.93 [EUR] at 32 [GB]).

- Storage Technology and Price (Figure 2: q2_storage_vs_price.png):
  Among the 4 major storage types (n = 1,264, 99.1% of the dataset), median prices
  follow a clear hierarchy: SSD + HDD (1,397.50 [EUR], n = 200) > SSD (1,197.00 [EUR],
  n = 635) > HDD (598.00 [EUR], n = 359) > Flash Storage (344.00 [EUR], n = 70).
  Flash Storage has the lowest median but an upper tail up to 2,139.97 [EUR] driven
  by Apple MacBook models.

- Weight, Category, and Outliers (Figure 3: q3_weight_type_price.png):
  Overall, weight correlates weakly with price (Pearson r = 0.2119, Spearman rho = -0.0250).
  Segmenting by TypeName reveals opposing patterns: Ultrabooks are light (median 1.30 [kg])
  and expensive (median 1,499.00 [EUR], within-group r = -0.18), while Gaming laptops
  (median 2.70 [kg], 1,492.80 [EUR], r = +0.53) and Workstations (median 2.31 [kg],
  2,064.90 [EUR], r = +0.39) are heavy and expensive.

- Extreme Observations:
  The IQR rule (Q3 + 1.5 * IQR) flags 28 high-price outliers above 2,827.75 [EUR],
  led by flagship Gaming and Workstation machines (e.g., Razer Blade Pro at
  6,099.00 [EUR] and HP ZBook 17 at 4,389.00 [EUR]).


2. WHAT THE ANALYSIS SUPPORTS
-----------------------------
- RAM is a strong, robust predictor of price: Even after excluding all 28 high-price
  outliers, the RAM-price relationship remains strong (Pearson r: 0.7403 -> 0.7113;
  Spearman rho: 0.7642 -> 0.7530; simple linear regression slope: 101.76 -> 98.28 [EUR]/[GB]).

- SSD-equipped laptops occupy a distinctly higher price tier: Laptops with SSD or
  dual SSD + HDD storage have median prices more than double those of HDD-only laptops.

- Market segmentation explains the weak overall weight-price link: Consumers pay
  both a portability premium (Ultrabooks) and a performance/cooling premium (Gaming
  and Workstations), which offset each other in aggregate statistics.

- High-price outliers are genuine market observations, not data errors: Excluding
  them lowers the mean price by 4.68% and the std by 14.52%, while barely shifting
  the median (-1.21%). Retaining them alongside robust metrics (median, IQR, Spearman)
  preserves true market representation.


3. WHAT WE CANNOT CONCLUDE
--------------------------
- No causal claims: The strong correlation between RAM and price (r = 0.7403) does
  NOT prove that adding RAM causes a ~100 [EUR]/[GB] price increase. Higher-RAM
  laptops are bundled with faster CPUs, dedicated GPUs, better screens, and premium
  brands. Without a multivariable model or controlled experiment, the isolated effect
  of RAM, storage type, or weight cannot be separated from confounding specs.

- No generalization to current market prices: The dataset reflects a historical
  hardware snapshot (e.g., Intel 6th-8th gen CPUs, Windows 7, Mac OS X) and cannot
  be directly extrapolated to today's laptop prices.

- No reliable conclusions for rare categories: Tiny subgroups—such as 64 [GB] RAM
  (n = 1), 24 [GB] RAM (n = 3), Hybrid storage (n = 8), Android (n = 2), and
  Samsung/ARM chips (n = 1)—cannot support statistical generalization.


4. KEY LIMITATIONS
------------------
- Unrecorded variables: 24 listings share identical specifications across all 14
  feature columns yet have different prices (e.g., Dell Inspiron 5570 ranging from
  797.41 [EUR] to 919.00 [EUR]), showing that unmeasured factors (retailer, warranty,
  build materials, battery life, promotions) also influence price.

- Potential category mislabeling: At least one extreme observation—the Lenovo
  Thinkpad P51 (4,899.00 [EUR], 32 [GB] RAM, 2.50 [kg])—is labeled 'Notebook'
  despite its Workstation-grade hardware and price.

- Bivariate focus: This analysis examined one or two variables at a time; a
  multivariable regression controlling simultaneously for CPU, GPU, screen resolution,
  storage capacity, brand, and TypeName is needed to estimate each feature's
  independent contribution to price.
"""