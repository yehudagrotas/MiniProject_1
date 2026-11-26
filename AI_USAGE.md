# AI Usage

AI assistance was used to create the initial repository scaffold, including
the README, dependency list, and empty notebook templates. The analysis and
conclusions have not been generated. Document any additional AI assistance
used while completing the notebooks, and verify all submitted work.
# AI Usage Documentation

## AI Tools Used
We used Google Gemini occasionally for brainstorming and troubleshooting, and VS Code with its built-in autocomplete while writing and running our code.

## Tasks Delegated to AI
- In Q1, we used Gemini to quickly compare a few ways to model neural spikes before writing our own simple Python loops, and to help clean up the English in our docstrings.
- In Q2, we used it for quick pandas syntax reminders, matplotlib plotting templates, and proofreading our final written report.
- We used VS Code autocomplete for minor syntax and formatting.

## Examples of Important AI-Generated Code or Suggestions
- In Q1, Gemini suggested adding a 0.002 [s] refractory period to our ISI loop so random intervals never come out negative, and suggested using the Coefficient of Variation (CV) alongside ISI histograms to separate the three firing patterns.
- In Q2, it gave us a quick starting snippet for mapping the OpSys categories and setting up the matplotlib boxplot and scatter plot layouts.

## How We Verified the Results
- We read through and tested every piece of code ourselves in VS Code to make sure we understood the math and logic behind it.
- In Q1, we ran our Part C checks to confirm all spikes stay between 0 and 5 [s], all ISIs are positive, increasing noise_std increases the ISI standard deviation, and a 0 [s] duration returns empty lists. We also checked the raster plots and histograms visually across multiple seeds.
- In Q2, we printed validation tables (pd.crosstab for OpSys_Clean and a deduplicated Memory vs. Storage type table) to verify our text parsing had zero missing or Unknown values.

## Suggestions We Challenged, Modified, or Independently Verified
- Simplified the Q1 Part C tests: Gemini suggested an overly complicated set of verification checks (running 50 [s] simulations and bundling multiple tests together). We skipped that and wrote three short, direct checks—one for temporal order, one for noise sensitivity, and one for the zero-duration edge case.
- Kept the 28 high-price outliers in Q2: Instead of dropping rows above the IQR upper fence (2,827.75 [EUR]), we inspected the flagged laptops ourselves (like the Razer Blade Pro at 6,099 [EUR] and HP ZBook 17 at 4,389 [EUR]), saw they were real flagship models, and decided to keep them. To verify this didn't distort our results, we wrote our own sensitivity filter (`laptop_data_no_outliers = laptop_data[laptop_data["Price (Euro)"] <= upper_price_fence]`) and compared the mean, median, correlations, and regression slope before and after.
- Spotted a mislabeled laptop in Q2: While checking the outlier table in Question 3, we noticed the Lenovo Thinkpad P51 (4,899 [EUR], 32 [GB] RAM) was labeled as a Notebook even though its specs make it a Workstation, so we noted this as a limitation in our report.
- Cleaned up the Q2 storage boxplot: We filtered the boxplot to focus on the 4 main storage types (n >= 70, covering 99.1% of the data) so tiny groups like Hybrid (8) wouldn't clutter the chart, while keeping the full breakdown in our summary table.
