#!/usr/bin/env python3
"""
4-Factor ANOVA Analysis Script - Simplified Version
===================================================
This script performs a comprehensive 4-factor ANOVA analysis including:
- Data loading and cleaning from Excel
- Assumptions testing (normality, homogeneity of variance)
- 4-factor ANOVA with interactions
- Post-hoc analysis
- Comprehensive visualization
- Detailed statistical reporting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, levene, normaltest
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

def load_and_clean_data(file_path):
    """Load and clean data from Excel file"""
    print("="*60)
    print("LOADING AND CLEANING DATA")
    print("="*60)
    
    # Read Excel file
    df = pd.read_excel(file_path)
    print(f"Original data shape: {df.shape}")
    
    # Find header row
    header_row = None
    for i, row in df.iterrows():
        values_str = ' '.join(str(v) for v in row.values if pd.notna(v))
        if 'A' in values_str and 'Result' in values_str:
            header_row = i
            break
    
    if header_row is not None:
        # Extract actual data
        clean_data = df.iloc[header_row:].copy()
        clean_data.columns = clean_data.iloc[0]
        clean_data = clean_data.iloc[1:].reset_index(drop=True)
        
        # Remove NaN columns and rows
        clean_data = clean_data.dropna(axis=1, how='all')
        clean_data = clean_data.dropna(axis=0, how='any')
        
        # Keep only the 4 factors and result
        clean_data = clean_data[['A', 'B', 'C', 'D', 'Result']]
        
        # Convert to proper types
        for col in ['A', 'B', 'C', 'D']:
            clean_data[col] = clean_data[col].astype('category')
        clean_data['Result'] = pd.to_numeric(clean_data['Result'])
    
    print(f"Cleaned data shape: {clean_data.shape}")
    print("\nCleaned data preview:")
    print(clean_data.head())
    print(f"\nFactor levels:")
    for col in ['A', 'B', 'C', 'D']:
        print(f"{col}: {sorted(clean_data[col].unique())}")
    
    return clean_data

def descriptive_statistics(data):
    """Generate descriptive statistics"""
    print("\n" + "="*60)
    print("DESCRIPTIVE STATISTICS")
    print("="*60)
    
    print("\nOverall descriptive statistics for Result:")
    print(data['Result'].describe())
    
    print(f"\nNumber of observations: {len(data)}")
    
    # Group statistics by each factor
    for factor in ['A', 'B', 'C', 'D']:
        print(f"\nDescriptive statistics by {factor}:")
        group_stats = data.groupby(factor)['Result'].describe()
        print(group_stats)

def test_assumptions(data):
    """Test ANOVA assumptions"""
    print("\n" + "="*60)
    print("TESTING ANOVA ASSUMPTIONS")
    print("="*60)
    
    # 1. Test for normality
    print("\n1. NORMALITY TESTS")
    print("-" * 30)
    
    # Shapiro-Wilk test
    stat_sw, p_sw = shapiro(data['Result'])
    print(f"Shapiro-Wilk test: statistic = {stat_sw:.4f}, p-value = {p_sw:.4f}")
    
    # D'Agostino's normality test
    stat_da, p_da = normaltest(data['Result'])
    print(f"D'Agostino test: statistic = {stat_da:.4f}, p-value = {p_da:.4f}")
    
    if p_sw > 0.05 and p_da > 0.05:
        print("✓ Data appears to be normally distributed (p > 0.05)")
    else:
        print("✗ Data may not be normally distributed (p ≤ 0.05)")
    
    # 2. Test for homogeneity of variance
    print("\n2. HOMOGENEITY OF VARIANCE TEST")
    print("-" * 30)
    
    results = {'normality': {'shapiro_p': p_sw, 'dagostino_p': p_da}, 'homogeneity': {}}
    
    for factor in ['A', 'B', 'C', 'D']:
        groups = [group['Result'].values for name, group in data.groupby(factor)]
        if len(groups) > 1:
            stat_lev, p_lev = levene(*groups)
            print(f"Levene's test for {factor}: statistic = {stat_lev:.4f}, p-value = {p_lev:.4f}")
            results['homogeneity'][factor] = p_lev
            if p_lev > 0.05:
                print(f"✓ Homogeneity of variance satisfied for {factor} (p > 0.05)")
            else:
                print(f"✗ Homogeneity of variance violated for {factor} (p ≤ 0.05)")
    
    return results

def perform_anova(data):
    """Perform 4-factor ANOVA"""
    print("\n" + "="*60)
    print("4-FACTOR ANOVA ANALYSIS")
    print("="*60)
    
    # Start with main effects model
    formula = "Result ~ A + B + C + D"
    print(f"Starting with main effects: {formula}")
    
    try:
        model = ols(formula, data=data).fit()
        anova_table = anova_lm(model, typ=2)
        
        print("\nMain Effects ANOVA Results:")
        print("=" * 60)
        print(anova_table)
        
        # Try to add interactions if there are enough degrees of freedom
        n_obs = len(data)
        print(f"\nNumber of observations: {n_obs}")
        
        if n_obs > 8:  # Need enough data for interactions
            try:
                # Add two-way interactions
                formula_2way = "Result ~ A + B + C + D + A:B + A:C + A:D + B:C + B:D + C:D"
                print(f"\nTrying with 2-way interactions: {formula_2way}")
                
                model_2way = ols(formula_2way, data=data).fit()
                anova_table_2way = anova_lm(model_2way, typ=2)
                
                print("\n2-Way Interactions ANOVA Results:")
                print("=" * 60)
                print(anova_table_2way)
                
                # Use the 2-way model if successful
                model = model_2way
                anova_table = anova_table_2way
                
            except Exception as e:
                print(f"2-way interactions failed: {e}")
                print("Using main effects only model")
        
        # Interpret results
        print("\n" + "="*60)
        print("INTERPRETATION OF RESULTS")
        print("="*60)
        
        alpha = 0.05
        significant_effects = []
        
        for effect in anova_table.index:
            if effect == 'Residual':
                continue
            p_value = anova_table.loc[effect, 'PR(>F)']
            f_stat = anova_table.loc[effect, 'F']
            
            if pd.notna(p_value):
                if p_value < alpha:
                    significance = "SIGNIFICANT"
                    significant_effects.append(effect)
                else:
                    significance = "NOT SIGNIFICANT"
                
                print(f"{effect}:")
                print(f"  F-statistic: {f_stat:.4f}")
                print(f"  p-value: {p_value:.4f}")
                print(f"  Result: {significance} (α = {alpha})")
                print()
        
        if significant_effects:
            print("SIGNIFICANT EFFECTS FOUND:")
            for effect in significant_effects:
                print(f"  • {effect}")
        else:
            print("NO SIGNIFICANT EFFECTS FOUND")
        
        return model, anova_table, significant_effects
        
    except Exception as e:
        print(f"Error in ANOVA analysis: {e}")
        return None, None, []

def post_hoc_analysis(data, anova_table, significant_effects):
    """Perform post-hoc analysis for significant effects"""
    print("\n" + "="*60)
    print("POST-HOC ANALYSIS")
    print("="*60)
    
    if not significant_effects:
        print("No significant effects found - skipping post-hoc analysis")
        return
    
    alpha = 0.05
    
    # Perform Tukey HSD for significant main effects
    for effect in significant_effects:
        if effect in ['A', 'B', 'C', 'D']:  # Main effects only
            try:
                print(f"\nTukey HSD Test for {effect}:")
                print("-" * 40)
                
                tukey_result = pairwise_tukeyhsd(data['Result'], data[effect])
                print(tukey_result)
                
            except Exception as e:
                print(f"Error in post-hoc analysis for {effect}: {e}")

def create_visualizations(data, model=None):
    """Create comprehensive visualizations"""
    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('4-Factor ANOVA Analysis Results', fontsize=16)
    
    # 1. Distribution of dependent variable
    sns.histplot(data=data, x='Result', bins=8, kde=True, ax=axes[0,0])
    axes[0,0].set_title('Distribution of Result Variable')
    axes[0,0].set_xlabel('Result')
    axes[0,0].set_ylabel('Frequency')
    
    # 2. Q-Q plot for normality
    stats.probplot(data['Result'], dist="norm", plot=axes[0,1])
    axes[0,1].set_title('Q-Q Plot (Normality Check)')
    
    # 3. Box plots for factors A and B
    sns.boxplot(data=data, x='A', y='Result', ax=axes[0,2])
    axes[0,2].set_title('Result by Factor A')
    
    # 4. Box plots for factors C and D
    sns.boxplot(data=data, x='B', y='Result', ax=axes[1,0])
    axes[1,0].set_title('Result by Factor B')
    
    # 5. Interaction plot A×B
    interaction_data = data.groupby(['A', 'B'])['Result'].mean().reset_index()
    if len(interaction_data) > 1:
        sns.lineplot(data=interaction_data, x='A', y='Result', hue='B', marker='o', ax=axes[1,1])
        axes[1,1].set_title('Interaction: A × B')
    else:
        axes[1,1].text(0.5, 0.5, 'Insufficient data\nfor interaction plot', 
                      ha='center', va='center', transform=axes[1,1].transAxes)
        axes[1,1].set_title('Interaction Plot')
    
    # 6. Mean plot for all factors
    means_data = []
    for factor in ['A', 'B', 'C', 'D']:
        factor_means = data.groupby(factor)['Result'].mean()
        for level, mean_val in factor_means.items():
            means_data.append({'Factor': factor, 'Level': str(level), 'Mean': mean_val})
    
    if means_data:
        means_df = pd.DataFrame(means_data)
        sns.barplot(data=means_df, x='Factor', y='Mean', hue='Level', ax=axes[1,2])
        axes[1,2].set_title('Mean Results by Factor Levels')
        axes[1,2].legend(title='Level')
    
    plt.tight_layout()
    plt.savefig('four_factor_anova_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional diagnostic plots if model exists
    if model is not None:
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
        fig2.suptitle('ANOVA Diagnostic Plots', fontsize=14)
        
        # Residuals vs Fitted
        fitted = model.fittedvalues
        residuals = model.resid
        axes2[0].scatter(fitted, residuals, alpha=0.7)
        axes2[0].axhline(y=0, color='r', linestyle='--')
        axes2[0].set_xlabel('Fitted Values')
        axes2[0].set_ylabel('Residuals')
        axes2[0].set_title('Residuals vs Fitted Values')
        
        # Normal Q-Q plot of residuals
        stats.probplot(residuals, dist="norm", plot=axes2[1])
        axes2[1].set_title('Q-Q Plot of Residuals')
        
        plt.tight_layout()
        plt.savefig('anova_diagnostics.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    print("Visualizations saved as:")
    print("  • four_factor_anova_results.png")
    if model is not None:
        print("  • anova_diagnostics.png")

def generate_report(data, model, anova_table, assumptions, significant_effects):
    """Generate comprehensive statistical report"""
    print("\n" + "="*80)
    print("COMPREHENSIVE STATISTICAL REPORT")
    print("="*80)
    
    report = []
    report.append("4-FACTOR ANOVA ANALYSIS REPORT")
    report.append("=" * 50)
    report.append(f"Analysis date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Data summary
    report.append("DATA SUMMARY:")
    report.append(f"  • Total observations: {len(data)}")
    report.append(f"  • Dependent variable: Result")
    report.append(f"  • Independent variables: A, B, C, D")
    
    for factor in ['A', 'B', 'C', 'D']:
        levels = list(data[factor].unique())
        report.append(f"    - {factor}: {len(levels)} levels {levels}")
    
    report.append("")
    
    # Descriptive statistics
    report.append("DESCRIPTIVE STATISTICS:")
    result_stats = data['Result'].describe()
    report.append(f"  • Mean: {result_stats['mean']:.2f}")
    report.append(f"  • Standard Deviation: {result_stats['std']:.2f}")
    report.append(f"  • Range: {result_stats['min']:.2f} to {result_stats['max']:.2f}")
    report.append("")
    
    # Assumptions testing results
    if assumptions:
        report.append("ASSUMPTION TESTING:")
        
        # Normality
        sw_p = assumptions['normality']['shapiro_p']
        da_p = assumptions['normality']['dagostino_p']
        report.append(f"  • Normality (Shapiro-Wilk): p = {sw_p:.4f}")
        report.append(f"  • Normality (D'Agostino): p = {da_p:.4f}")
        
        if sw_p > 0.05 and da_p > 0.05:
            report.append("    → Data appears normally distributed")
        else:
            report.append("    → Data may violate normality assumption")
        
        # Homogeneity of variance
        report.append("  • Homogeneity of variance (Levene's test):")
        for factor, p_val in assumptions['homogeneity'].items():
            report.append(f"    - {factor}: p = {p_val:.4f}")
            if p_val > 0.05:
                report.append(f"      → Homogeneity satisfied")
            else:
                report.append(f"      → Homogeneity violated")
    
    report.append("")
    
    # ANOVA results
    if anova_table is not None:
        report.append("ANOVA RESULTS:")
        alpha = 0.05
        
        for effect in anova_table.index:
            if effect == 'Residual':
                continue
                
            try:
                f_stat = anova_table.loc[effect, 'F']
                p_value = anova_table.loc[effect, 'PR(>F)']
                
                if pd.notna(p_value):
                    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                    
                    report.append(f"  • {effect}:")
                    report.append(f"    - F({anova_table.loc[effect, 'df']:.0f}) = {f_stat:.3f}, p = {p_value:.4f} {significance}")
                    
                    if p_value < alpha:
                        report.append(f"    - SIGNIFICANT effect detected")
                    else:
                        report.append(f"    - No significant effect")
            except:
                continue
        
        # Effect sizes (eta-squared)
        if len(anova_table) > 1:
            ss_total = anova_table['sum_sq'].sum()
            report.append("")
            report.append("EFFECT SIZES (η²):")
            for effect in anova_table.index:
                if effect != 'Residual':
                    try:
                        ss_effect = anova_table.loc[effect, 'sum_sq']
                        eta_squared = ss_effect / ss_total
                        report.append(f"  • {effect}: η² = {eta_squared:.3f}")
                        
                        # Interpret effect size
                        if eta_squared < 0.01:
                            interpretation = "small"
                        elif eta_squared < 0.06:
                            interpretation = "medium"
                        else:
                            interpretation = "large"
                        report.append(f"    → {interpretation} effect size")
                    except:
                        continue
    
    report.append("")
    
    # Conclusions
    report.append("CONCLUSIONS:")
    if significant_effects:
        report.append(f"  • {len(significant_effects)} significant effect(s) detected:")
        for effect in significant_effects:
            report.append(f"    - {effect}")
        report.append("  • Post-hoc tests recommended for significant effects")
    else:
        report.append("  • No significant effects detected")
        report.append("  • Consider increasing sample size or checking data quality")
    
    # Statistical recommendations
    report.append("")
    report.append("RECOMMENDATIONS:")
    
    if assumptions and assumptions['normality']['shapiro_p'] <= 0.05:
        report.append("  • Consider data transformation due to non-normality")
    
    if assumptions:
        violation_count = sum(1 for p in assumptions['homogeneity'].values() if p <= 0.05)
        if violation_count > 0:
            report.append("  • Consider robust ANOVA methods due to variance heterogeneity")
    
    if len(data) < 30:
        report.append("  • Small sample size may limit statistical power")
    
    report.append("  • Validate results with additional data if possible")
    report.append("  • Consider practical significance alongside statistical significance")
    
    # Print and save report
    full_report = "\n".join(report)
    print(full_report)
    
    # Save to file
    with open('anova_report.txt', 'w') as f:
        f.write(full_report)
    
    print(f"\nReport saved as 'anova_report.txt'")
    
    return full_report

def main():
    """Main function to run the analysis"""
    print("Starting 4-Factor ANOVA Analysis...")
    print("=" * 60)
    
    try:
        # Load and clean data
        data = load_and_clean_data('Data for ANOVA.xlsx')
        
        # Generate descriptive statistics
        descriptive_statistics(data)
        
        # Test assumptions
        assumptions = test_assumptions(data)
        
        # Perform ANOVA
        model, anova_table, significant_effects = perform_anova(data)
        
        # Post-hoc analysis
        if significant_effects:
            post_hoc_analysis(data, anova_table, significant_effects)
        
        # Create visualizations
        create_visualizations(data, model)
        
        # Generate comprehensive report
        generate_report(data, model, anova_table, assumptions, significant_effects)
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print("Generated files:")
        print("  • four_factor_anova_results.png (main visualizations)")
        if model is not None:
            print("  • anova_diagnostics.png (diagnostic plots)")
        print("  • anova_report.txt (detailed report)")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()