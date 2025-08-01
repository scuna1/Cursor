# 4-Factor ANOVA Analysis Project

## Overview
This project performs a comprehensive 4-factor ANOVA (Analysis of Variance) test on data from an Excel spreadsheet. The analysis includes assumptions testing, statistical modeling, visualization, and detailed reporting.

## Data Description
- **Source**: `Data for ANOVA.xlsx`
- **Sample Size**: 12 observations
- **Design**: 2×2×2×2 factorial design
- **Factors**: 
  - Factor A: 2 levels (0, 1)
  - Factor B: 2 levels (0, 1) 
  - Factor C: 2 levels (0, 1)
  - Factor D: 2 levels (0, 1)
- **Response Variable**: Result (continuous, range: 20-108)

## Analysis Components

### 1. Data Loading and Cleaning
- Automatic detection of header row in Excel file
- Data type conversion and categorical encoding
- Missing data handling

### 2. Descriptive Statistics
- Summary statistics for response variable
- Factor-level means and distributions
- Data quality assessment

### 3. Assumptions Testing
- **Normality Tests**:
  - Shapiro-Wilk test: p = 0.0020 ⚠️
  - D'Agostino test: p = 0.0007 ⚠️
  - *Warning*: Data may violate normality assumption
- **Homogeneity of Variance** (Levene's test):
  - All factors: p > 0.05 ✅
  - Assumption satisfied for all factors

### 4. ANOVA Results
**Main Effects Model**: `Result ~ A + B + C + D`

| Factor | F-statistic | p-value | Significance | Effect Size (η²) |
|--------|-------------|---------|--------------|------------------|
| A      | 0.225       | 0.649   | ns           | 0.000 (small)    |
| **B**  | **725.761** | **<0.001** | **\*\*\*** | **0.989 (large)** |
| C      | 0.887       | 0.378   | ns           | 0.001 (small)    |
| D      | 0.197       | 0.670   | ns           | 0.000 (small)    |

**Model Performance**:
- R² = 0.990 (99% variance explained)
- Adjusted R² = 0.985
- Model F(4,7) = 181.722, p < 0.001

### 5. Post-Hoc Analysis
**Factor B** (significant effect):
- Tukey HSD test: p < 0.001
- Level 0 mean: 25.83
- Level 1 mean: 101.50
- **Mean difference: 75.67 points** (very large practical effect)

## Key Findings

### Primary Results
1. **Factor B has a highly significant effect** on the response variable (p < 0.001)
2. **Large practical impact**: 75.67-point difference between Factor B levels
3. **Factors A, C, and D show no significant effects**
4. **Model explains 99% of the variance** in the data

### Statistical Concerns
- ⚠️ **Normality violation**: Consider data transformation
- ⚠️ **Small sample size** (n=12): Limits statistical power
- ✅ **Homogeneity of variance**: Assumption satisfied

## Generated Files

### Scripts
- `four_factor_anova.py` - Complete analysis class (comprehensive version)
- `four_factor_anova_simple.py` - Simplified analysis script (recommended)

### Reports
- `comprehensive_anova_report.txt` - Detailed statistical report with interpretation
- `posthoc_analysis.txt` - Post-hoc analysis results for significant effects

### Visualizations
- `four_factor_anova_results.png` - Main analysis plots (6-panel figure)
  - Distribution of response variable
  - Q-Q plot for normality assessment
  - Box plots by factor levels
  - Interaction plots
  - Mean comparisons
- `anova_diagnostics.png` - Model diagnostic plots
  - Residuals vs fitted values
  - Q-Q plot of residuals

## Technical Details

### Software Requirements
```bash
# Python packages (installed via apt)
python3-pandas
python3-scipy
python3-matplotlib
python3-seaborn
python3-statsmodels
python3-openpyxl
```

### Analysis Specifications
- **ANOVA Type**: Type II Sum of Squares
- **Significance Level**: α = 0.05
- **Effect Size Measure**: Eta-squared (η²)
- **Post-hoc Test**: Tukey HSD (for pairwise comparisons)

### Methodology
1. **Data Preprocessing**: Automatic header detection and type conversion
2. **Assumption Testing**: Shapiro-Wilk, D'Agostino, and Levene's tests
3. **Model Fitting**: Ordinary Least Squares (OLS) regression
4. **Effect Size Calculation**: Eta-squared for practical significance
5. **Post-hoc Analysis**: Tukey HSD for significant main effects

## Recommendations

### Statistical
1. **Consider data transformation** to address normality violation
2. **Increase sample size** for more reliable results (current n=12 is small)
3. **Validate findings** with independent dataset
4. **Focus on Factor B** as the primary driver of outcomes

### Practical
1. **Factor B is the critical variable** - strong effect on results
2. **Factors A, C, D can likely be ignored** - no significant impact
3. **Consider practical significance** alongside statistical significance
4. **Large effect size** suggests real-world importance of Factor B

## Usage

### Quick Start
```bash
# Run the simplified analysis
python3 four_factor_anova_simple.py

# Files will be generated:
# - comprehensive_anova_report.txt
# - four_factor_anova_results.png
# - anova_diagnostics.png
# - posthoc_analysis.txt
```

### Custom Analysis
```python
from four_factor_anova_simple import *

# Load your own data
data = load_and_clean_data('your_data.xlsx')

# Run specific components
descriptive_statistics(data)
assumptions = test_assumptions(data)
model, anova_table, significant_effects = perform_anova(data)
```

## Interpretation Summary

**Bottom Line**: Factor B is the only variable that significantly affects the outcome, with a very large practical effect (75+ point difference). The model is highly predictive (R² = 0.99), but the small sample size and normality violations warrant caution in generalizing results.

---

*Analysis completed on 2025-08-01 using Python statistical computing environment*