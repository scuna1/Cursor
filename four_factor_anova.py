#!/usr/bin/env python3
"""
4-Factor ANOVA Analysis Script
==============================
This script performs a comprehensive 4-factor ANOVA analysis including:
- Data loading and cleaning from Excel
- Assumptions testing (normality, homogeneity of variance)
- 4-factor ANOVA with all interactions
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
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FourFactorANOVA:
    """Class to perform comprehensive 4-factor ANOVA analysis"""
    
    def __init__(self, file_path):
        """Initialize with Excel file path"""
        self.file_path = file_path
        self.data = None
        self.clean_data = None
        self.model = None
        self.anova_table = None
        self.results = {}
        
    def load_and_clean_data(self):
        """Load and clean data from Excel file"""
        print("="*60)
        print("LOADING AND CLEANING DATA")
        print("="*60)
        
        # Read Excel file
        self.data = pd.read_excel(self.file_path)
        print(f"Original data shape: {self.data.shape}")
        print("\nFirst few rows of raw data:")
        print(self.data.head())
        
        # Find the actual header row (look for 'A', 'B', 'C', 'D', 'Result')
        header_row = None
        for i, row in self.data.iterrows():
            if 'A' in str(row.values) and 'Result' in str(row.values):
                header_row = i
                break
        
        if header_row is not None:
            # Extract the actual data starting from header row
            self.clean_data = self.data.iloc[header_row:].copy()
            self.clean_data.columns = self.clean_data.iloc[0]  # Set first row as headers
            self.clean_data = self.clean_data.iloc[1:].reset_index(drop=True)  # Remove header row
            
            # Remove any unnamed columns or NaN columns
            unnamed_mask = self.clean_data.columns.astype(str).str.contains('^Unnamed')
            self.clean_data = self.clean_data.loc[:, ~unnamed_mask]
            self.clean_data = self.clean_data.dropna(axis=1, how='all')
            self.clean_data = self.clean_data.dropna(axis=0, how='any')
            
        else:
            # If no clear header found, try to use the data as is with proper column names
            print("No clear header found. Using alternative approach...")
            # Assuming the data structure based on common 4-factor design
            non_null_cols = [col for col in self.data.columns if not self.data[col].isnull().all()]
            if len(non_null_cols) >= 5:  # At least 4 factors + 1 response
                self.clean_data = self.data[non_null_cols].dropna()
                # Rename columns to standard names
                col_names = ['A', 'B', 'C', 'D', 'Result'][:len(self.clean_data.columns)]
                self.clean_data.columns = col_names
        
        # Convert factor columns to categorical and ensure Result is numeric
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        for col in factor_cols:
            self.clean_data[col] = self.clean_data[col].astype('category')
        
        if 'Result' in self.clean_data.columns:
            self.clean_data['Result'] = pd.to_numeric(self.clean_data['Result'], errors='coerce')
            self.clean_data = self.clean_data.dropna(subset=['Result'])
        
        print(f"\nCleaned data shape: {self.clean_data.shape}")
        print("\nCleaned data preview:")
        print(self.clean_data.head(10))
        print(f"\nData types:")
        print(self.clean_data.dtypes)
        print(f"\nFactor levels:")
        for col in factor_cols:
            print(f"{col}: {sorted(self.clean_data[col].unique())}")
        
        return self.clean_data
    
    def descriptive_statistics(self):
        """Generate descriptive statistics"""
        print("\n" + "="*60)
        print("DESCRIPTIVE STATISTICS")
        print("="*60)
        
        print("\nOverall descriptive statistics for Result:")
        print(self.clean_data['Result'].describe())
        
        print(f"\nNumber of observations: {len(self.clean_data)}")
        
        # Group statistics by each factor
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        
        for factor in factor_cols:
            print(f"\nDescriptive statistics by {factor}:")
            group_stats = self.clean_data.groupby(factor)['Result'].describe()
            print(group_stats)
        
        # Combined factor level statistics
        if len(factor_cols) >= 2:
            print(f"\nDescriptive statistics by {factor_cols[0]} and {factor_cols[1]}:")
            combined_stats = self.clean_data.groupby([factor_cols[0], factor_cols[1]])['Result'].describe()
            print(combined_stats)
    
    def test_assumptions(self):
        """Test ANOVA assumptions"""
        print("\n" + "="*60)
        print("TESTING ANOVA ASSUMPTIONS")
        print("="*60)
        
        # 1. Test for normality
        print("\n1. NORMALITY TESTS")
        print("-" * 30)
        
        # Shapiro-Wilk test (for small samples)
        stat_sw, p_sw = shapiro(self.clean_data['Result'])
        print(f"Shapiro-Wilk test: statistic = {stat_sw:.4f}, p-value = {p_sw:.4f}")
        
        # D'Agostino's normality test (for larger samples)
        stat_da, p_da = normaltest(self.clean_data['Result'])
        print(f"D'Agostino test: statistic = {stat_da:.4f}, p-value = {p_da:.4f}")
        
        if p_sw > 0.05 and p_da > 0.05:
            print("✓ Data appears to be normally distributed (p > 0.05)")
        else:
            print("✗ Data may not be normally distributed (p ≤ 0.05)")
        
        # 2. Test for homogeneity of variance
        print("\n2. HOMOGENEITY OF VARIANCE TEST")
        print("-" * 30)
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        
        # Test homogeneity for each factor
        for factor in factor_cols:
            groups = [group['Result'].values for name, group in self.clean_data.groupby(factor)]
            if len(groups) > 1:
                stat_lev, p_lev = levene(*groups)
                print(f"Levene's test for {factor}: statistic = {stat_lev:.4f}, p-value = {p_lev:.4f}")
                if p_lev > 0.05:
                    print(f"✓ Homogeneity of variance satisfied for {factor} (p > 0.05)")
                else:
                    print(f"✗ Homogeneity of variance violated for {factor} (p ≤ 0.05)")
        
        # Store assumption test results
        self.results['assumptions'] = {
            'normality': {'shapiro_p': p_sw, 'dagostino_p': p_da},
            'homogeneity': {}
        }
        
        for factor in factor_cols:
            groups = [group['Result'].values for name, group in self.clean_data.groupby(factor)]
            if len(groups) > 1:
                _, p_lev = levene(*groups)
                self.results['assumptions']['homogeneity'][factor] = p_lev
    
    def perform_anova(self):
        """Perform 4-factor ANOVA with all interactions"""
        print("\n" + "="*60)
        print("4-FACTOR ANOVA ANALYSIS")
        print("="*60)
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        
        if len(factor_cols) < 4:
            print(f"Warning: Only {len(factor_cols)} factors found. Adjusting analysis...")
            # Pad with dummy factors if needed
            for i in range(len(factor_cols), 4):
                dummy_factor = f'Factor_{chr(65+i)}'
                self.clean_data[dummy_factor] = 1
                factor_cols.append(dummy_factor)
        
        # Create the ANOVA formula with all main effects and interactions
        formula_parts = []
        
        # Main effects
        formula_parts.extend(factor_cols[:4])
        
        # Two-way interactions
        for i in range(4):
            for j in range(i+1, 4):
                formula_parts.append(f"{factor_cols[i]}:{factor_cols[j]}")
        
        # Three-way interactions
        for i in range(4):
            for j in range(i+1, 4):
                for k in range(j+1, 4):
                    formula_parts.append(f"{factor_cols[i]}:{factor_cols[j]}:{factor_cols[k]}")
        
        # Four-way interaction
        formula_parts.append(f"{factor_cols[0]}:{factor_cols[1]}:{factor_cols[2]}:{factor_cols[3]}")
        
        formula = f"Result ~ {' + '.join(formula_parts)}"
        print(f"ANOVA Formula: {formula}")
        
        try:
            # Fit the model
            self.model = ols(formula, data=self.clean_data).fit()
            
            # Perform ANOVA
            self.anova_table = anova_lm(self.model, typ=2)
            
            print("\nANOVA Results:")
            print("=" * 80)
            print(self.anova_table)
            
            # Store results
            self.results['anova'] = self.anova_table
            self.results['model'] = self.model
            
            # Interpret results
            print("\n" + "="*60)
            print("INTERPRETATION OF RESULTS")
            print("="*60)
            
            alpha = 0.05
            significant_effects = []
            
            for effect in self.anova_table.index:
                if effect == 'Residual':
                    continue
                p_value = self.anova_table.loc[effect, 'PR(>F)']
                f_stat = self.anova_table.loc[effect, 'F']
                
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
                
        except Exception as e:
            print(f"Error in ANOVA analysis: {e}")
            print("This might be due to insufficient data or model complexity.")
            # Try simpler model
            self.perform_simplified_anova()
    
    def perform_simplified_anova(self):
        """Perform simplified ANOVA if full model fails"""
        print("\nPerforming simplified ANOVA analysis...")
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        
        # Try main effects only
        try:
            formula = f"Result ~ {' + '.join(factor_cols[:4])}"
            print(f"Simplified Formula: {formula}")
            
            self.model = ols(formula, data=self.clean_data).fit()
            self.anova_table = anova_lm(self.model, typ=2)
            
            print("\nSimplified ANOVA Results (Main Effects Only):")
            print("=" * 60)
            print(self.anova_table)
            
            self.results['anova'] = self.anova_table
            self.results['model'] = self.model
            
        except Exception as e:
            print(f"Error in simplified ANOVA: {e}")
    
    def post_hoc_analysis(self):
        """Perform post-hoc analysis for significant effects"""
        print("\n" + "="*60)
        print("POST-HOC ANALYSIS")
        print("="*60)
        
        if self.anova_table is None:
            print("No ANOVA results available for post-hoc analysis.")
            return
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        alpha = 0.05
        
        # Perform Tukey HSD for each significant main effect
        for factor in factor_cols:
            try:
                if factor in self.anova_table.index:
                    p_value = self.anova_table.loc[factor, 'PR(>F)']
                    if pd.notna(p_value) and p_value < alpha:
                        print(f"\nTukey HSD Test for {factor}:")
                        print("-" * 40)
                        
                        tukey_result = pairwise_tukeyhsd(
                            self.clean_data['Result'], 
                            self.clean_data[factor]
                        )
                        print(tukey_result)
                        
                        # Store results
                        if 'post_hoc' not in self.results:
                            self.results['post_hoc'] = {}
                        self.results['post_hoc'][factor] = tukey_result
                        
            except Exception as e:
                print(f"Error in post-hoc analysis for {factor}: {e}")
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        
        # Create a large figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Distribution of dependent variable
        plt.subplot(3, 3, 1)
        sns.histplot(data=self.clean_data, x='Result', bins=15, kde=True)
        plt.title('Distribution of Result Variable')
        plt.xlabel('Result')
        plt.ylabel('Frequency')
        
        # 2. Q-Q plot for normality
        plt.subplot(3, 3, 2)
        stats.probplot(self.clean_data['Result'], dist="norm", plot=plt)
        plt.title('Q-Q Plot (Normality Check)')
        
        # 3. Residuals vs Fitted
        if self.model is not None:
            plt.subplot(3, 3, 3)
            fitted = self.model.fittedvalues
            residuals = self.model.resid
            plt.scatter(fitted, residuals, alpha=0.6)
            plt.axhline(y=0, color='r', linestyle='--')
            plt.xlabel('Fitted Values')
            plt.ylabel('Residuals')
            plt.title('Residuals vs Fitted Values')
        
        # 4-7. Box plots for each factor
        for i, factor in enumerate(factor_cols[:4]):
            plt.subplot(3, 3, i+4)
            try:
                sns.boxplot(data=self.clean_data, x=factor, y='Result')
                plt.title(f'Result by {factor}')
                plt.xticks(rotation=45)
            except Exception as e:
                plt.text(0.5, 0.5, f'Error plotting {factor}', 
                        ha='center', va='center', transform=plt.gca().transAxes)
        
        # 8. Interaction plot (if we have at least 2 factors)
        if len(factor_cols) >= 2:
            plt.subplot(3, 3, 8)
            try:
                interaction_data = self.clean_data.groupby([factor_cols[0], factor_cols[1]])['Result'].mean().reset_index()
                sns.lineplot(data=interaction_data, x=factor_cols[0], y='Result', hue=factor_cols[1], marker='o')
                plt.title(f'Interaction: {factor_cols[0]} × {factor_cols[1]}')
                plt.xticks(rotation=45)
            except Exception as e:
                plt.text(0.5, 0.5, f'Error creating interaction plot', 
                        ha='center', va='center', transform=plt.gca().transAxes)
        
        # 9. Mean plot
        plt.subplot(3, 3, 9)
        try:
            means_data = []
            for factor in factor_cols[:4]:
                factor_means = self.clean_data.groupby(factor)['Result'].mean()
                for level, mean_val in factor_means.items():
                    means_data.append({'Factor': factor, 'Level': str(level), 'Mean': mean_val})
            
            if means_data:
                means_df = pd.DataFrame(means_data)
                sns.barplot(data=means_df, x='Level', y='Mean', hue='Factor')
                plt.title('Mean Results by Factor Levels')
                plt.xticks(rotation=45)
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        except Exception as e:
            plt.text(0.5, 0.5, f'Error creating means plot', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        plt.tight_layout()
        plt.savefig('four_factor_anova_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'four_factor_anova_analysis.png'")
    
    def generate_report(self):
        """Generate comprehensive statistical report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE STATISTICAL REPORT")
        print("="*80)
        
        report = []
        report.append("4-FACTOR ANOVA ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Data source: {self.file_path}")
        report.append(f"Analysis date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Data summary
        report.append("DATA SUMMARY:")
        report.append(f"  • Total observations: {len(self.clean_data)}")
        report.append(f"  • Dependent variable: Result")
        
        factor_cols = [col for col in self.clean_data.columns if col != 'Result']
        report.append(f"  • Independent variables: {', '.join(factor_cols)}")
        
        for factor in factor_cols:
            levels = list(self.clean_data[factor].unique())
            report.append(f"    - {factor}: {len(levels)} levels {levels}")
        
        report.append("")
        
        # Descriptive statistics
        report.append("DESCRIPTIVE STATISTICS:")
        result_stats = self.clean_data['Result'].describe()
        report.append(f"  • Mean: {result_stats['mean']:.2f}")
        report.append(f"  • Standard Deviation: {result_stats['std']:.2f}")
        report.append(f"  • Range: {result_stats['min']:.2f} to {result_stats['max']:.2f}")
        report.append("")
        
        # Assumptions testing results
        if 'assumptions' in self.results:
            report.append("ASSUMPTION TESTING:")
            
            # Normality
            sw_p = self.results['assumptions']['normality']['shapiro_p']
            da_p = self.results['assumptions']['normality']['dagostino_p']
            report.append(f"  • Normality (Shapiro-Wilk): p = {sw_p:.4f}")
            report.append(f"  • Normality (D'Agostino): p = {da_p:.4f}")
            
            if sw_p > 0.05 and da_p > 0.05:
                report.append("    → Data appears normally distributed")
            else:
                report.append("    → Data may violate normality assumption")
            
            # Homogeneity of variance
            report.append("  • Homogeneity of variance (Levene's test):")
            for factor, p_val in self.results['assumptions']['homogeneity'].items():
                report.append(f"    - {factor}: p = {p_val:.4f}")
                if p_val > 0.05:
                    report.append(f"      → Homogeneity satisfied")
                else:
                    report.append(f"      → Homogeneity violated")
        
        report.append("")
        
        # ANOVA results
        if self.anova_table is not None:
            report.append("ANOVA RESULTS:")
            alpha = 0.05
            significant_effects = []
            
            for effect in self.anova_table.index:
                if effect == 'Residual':
                    continue
                    
                try:
                    f_stat = self.anova_table.loc[effect, 'F']
                    p_value = self.anova_table.loc[effect, 'PR(>F)']
                    
                    if pd.notna(p_value):
                        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                        
                        report.append(f"  • {effect}:")
                        report.append(f"    - F({self.anova_table.loc[effect, 'df']:.0f}) = {f_stat:.3f}, p = {p_value:.4f} {significance}")
                        
                        if p_value < alpha:
                            significant_effects.append(effect)
                            report.append(f"    - SIGNIFICANT effect detected")
                        else:
                            report.append(f"    - No significant effect")
                except:
                    continue
            
            # Effect sizes (eta-squared)
            if len(self.anova_table) > 1:
                ss_total = self.anova_table['sum_sq'].sum()
                report.append("")
                report.append("EFFECT SIZES (η²):")
                for effect in self.anova_table.index:
                    if effect != 'Residual':
                        try:
                            ss_effect = self.anova_table.loc[effect, 'sum_sq']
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
        if 'anova' in self.results and self.anova_table is not None:
            significant_effects = []
            for effect in self.anova_table.index:
                if effect != 'Residual':
                    try:
                        p_value = self.anova_table.loc[effect, 'PR(>F)']
                        if pd.notna(p_value) and p_value < 0.05:
                            significant_effects.append(effect)
                    except:
                        continue
            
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
        
        if 'assumptions' in self.results:
            sw_p = self.results['assumptions']['normality']['shapiro_p']
            if sw_p <= 0.05:
                report.append("  • Consider data transformation due to non-normality")
            
            violation_count = sum(1 for p in self.results['assumptions']['homogeneity'].values() if p <= 0.05)
            if violation_count > 0:
                report.append("  • Consider robust ANOVA methods due to variance heterogeneity")
        
        if len(self.clean_data) < 30:
            report.append("  • Small sample size may limit statistical power")
        
        report.append("  • Validate results with additional data if possible")
        report.append("  • Consider practical significance alongside statistical significance")
        
        # Print and save report
        full_report = "\n".join(report)
        print(full_report)
        
        # Save to file
        with open('four_factor_anova_report.txt', 'w') as f:
            f.write(full_report)
        
        print(f"\nReport saved as 'four_factor_anova_report.txt'")
        
        return full_report
    
    def run_complete_analysis(self):
        """Run the complete 4-factor ANOVA analysis pipeline"""
        print("Starting 4-Factor ANOVA Analysis...")
        print("=" * 60)
        
        try:
            # Load and clean data
            self.load_and_clean_data()
            
            # Generate descriptive statistics
            self.descriptive_statistics()
            
            # Test assumptions
            self.test_assumptions()
            
            # Perform ANOVA
            self.perform_anova()
            
            # Post-hoc analysis
            self.post_hoc_analysis()
            
            # Create visualizations
            self.create_visualizations()
            
            # Generate comprehensive report
            self.generate_report()
            
            print("\n" + "="*60)
            print("ANALYSIS COMPLETE!")
            print("="*60)
            print("Generated files:")
            print("  • four_factor_anova_analysis.png (visualizations)")
            print("  • four_factor_anova_report.txt (detailed report)")
            
        except Exception as e:
            print(f"Error during analysis: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function to run the analysis"""
    # Initialize the analysis
    anova_analysis = FourFactorANOVA('Data for ANOVA.xlsx')
    
    # Run complete analysis
    anova_analysis.run_complete_analysis()

if __name__ == "__main__":
    main()