#!/usr/bin/env python3
"""
Statistical Analysis for Unemployment Data
=========================================

This module performs comprehensive statistical analysis including hypothesis testing,
correlation analysis, time series decomposition, and statistical modeling.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, f_oneway, pearsonr, spearmanr, chi2_contingency
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

class StatisticalAnalyzer:
    """
    Statistical analyzer for unemployment data
    """
    
    def __init__(self, data):
        """Initialize with data"""
        self.data = data
        self.results = {}
        
    def descriptive_statistics(self):
        """Generate comprehensive descriptive statistics"""
        print("Generating descriptive statistics...")
        
        # Basic statistics for numerical columns
        numerical_cols = ['Estimated Unemployment Rate (%)', 
                         'Estimated Employed', 
                         'Estimated Labour Participation Rate (%)']
        
        desc_stats = self.data[numerical_cols].describe()
        
        # Additional statistics
        additional_stats = {}
        for col in numerical_cols:
            additional_stats[col] = {
                'Skewness': stats.skew(self.data[col].dropna()),
                'Kurtosis': stats.kurtosis(self.data[col].dropna()),
                'Coefficient of Variation': self.data[col].std() / self.data[col].mean(),
                'IQR': self.data[col].quantile(0.75) - self.data[col].quantile(0.25)
            }
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Histograms
        for i, col in enumerate(numerical_cols):
            row = i // 2
            col_idx = i % 2
            axes[row, col_idx].hist(self.data[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
            axes[row, col_idx].set_title(f'Distribution of {col}')
            axes[row, col_idx].set_xlabel(col)
            axes[row, col_idx].set_ylabel('Frequency')
            axes[row, col_idx].grid(True, alpha=0.3)
        
        # Box plots
        axes[1, 1].boxplot([self.data[col].dropna() for col in numerical_cols], 
                          labels=[col.split('(')[0].strip() for col in numerical_cols])
        axes[1, 1].set_title('Box Plots of Key Variables')
        axes[1, 1].set_ylabel('Values')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('descriptive_statistics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return desc_stats, additional_stats
        
    def normality_tests(self):
        """Perform normality tests on key variables"""
        print("Performing normality tests...")
        
        numerical_cols = ['Estimated Unemployment Rate (%)', 
                         'Estimated Employed', 
                         'Estimated Labour Participation Rate (%)']
        
        normality_results = {}
        
        for col in numerical_cols:
            data_clean = self.data[col].dropna()
            
            # Shapiro-Wilk test
            shapiro_stat, shapiro_p = stats.shapiro(data_clean)
            
            # Anderson-Darling test
            anderson_result = stats.anderson(data_clean)
            
            # Kolmogorov-Smirnov test
            ks_stat, ks_p = stats.kstest(data_clean, 'norm', 
                                       args=(data_clean.mean(), data_clean.std()))
            
            normality_results[col] = {
                'Shapiro-Wilk': {'statistic': shapiro_stat, 'p_value': shapiro_p},
                'Anderson-Darling': {'statistic': anderson_result.statistic, 'critical_values': anderson_result.critical_values},
                'Kolmogorov-Smirnov': {'statistic': ks_stat, 'p_value': ks_p}
            }
        
        # Create Q-Q plots
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, col in enumerate(numerical_cols):
            data_clean = self.data[col].dropna()
            stats.probplot(data_clean, dist="norm", plot=axes[i])
            axes[i].set_title(f'Q-Q Plot for {col}')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('normality_tests.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return normality_results
        
    def correlation_analysis(self):
        """Perform comprehensive correlation analysis"""
        print("Performing correlation analysis...")
        
        numerical_cols = ['Estimated Unemployment Rate (%)', 
                         'Estimated Employed', 
                         'Estimated Labour Participation Rate (%)']
        
        # Pearson correlation
        pearson_corr = self.data[numerical_cols].corr(method='pearson')
        
        # Spearman correlation
        spearman_corr = self.data[numerical_cols].corr(method='spearman')
        
        # Kendall correlation
        kendall_corr = self.data[numerical_cols].corr(method='kendall')
        
        # Test significance of correlations
        correlation_tests = {}
        
        for i, col1 in enumerate(numerical_cols):
            for j, col2 in enumerate(numerical_cols):
                if i < j:  # Avoid duplicate pairs
                    data1 = self.data[col1].dropna()
                    data2 = self.data[col2].dropna()
                    
                    # Align data
                    common_idx = data1.index.intersection(data2.index)
                    data1_aligned = data1[common_idx]
                    data2_aligned = data2[common_idx]
                    
                    # Pearson test
                    pearson_r, pearson_p = pearsonr(data1_aligned, data2_aligned)
                    
                    # Spearman test
                    spearman_r, spearman_p = spearmanr(data1_aligned, data2_aligned)
                    
                    correlation_tests[f"{col1} vs {col2}"] = {
                        'Pearson': {'r': pearson_r, 'p_value': pearson_p},
                        'Spearman': {'r': spearman_r, 'p_value': spearman_p}
                    }
        
        # Create correlation heatmaps
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # Pearson correlation heatmap
        sns.heatmap(pearson_corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[0], cbar_kws={"shrink": .8})
        axes[0].set_title('Pearson Correlation Matrix')
        
        # Spearman correlation heatmap
        sns.heatmap(spearman_corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[1], cbar_kws={"shrink": .8})
        axes[1].set_title('Spearman Correlation Matrix')
        
        # Kendall correlation heatmap
        sns.heatmap(kendall_corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[2], cbar_kws={"shrink": .8})
        axes[2].set_title('Kendall Correlation Matrix')
        
        plt.tight_layout()
        plt.savefig('correlation_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return pearson_corr, spearman_corr, kendall_corr, correlation_tests
        
    def hypothesis_testing(self):
        """Perform hypothesis testing"""
        print("Performing hypothesis testing...")
        
        # Define COVID periods
        covid_start = pd.to_datetime('2020-03-01')
        pre_covid = self.data[self.data['Date'] < covid_start]['Estimated Unemployment Rate (%)'].dropna()
        covid_period = self.data[self.data['Date'] >= covid_start]['Estimated Unemployment Rate (%)'].dropna()
        
        # 1. T-test: Compare unemployment rates before and during COVID
        t_stat, t_p_value = ttest_ind(pre_covid, covid_period)
        
        # 2. Mann-Whitney U test (non-parametric alternative)
        u_stat, u_p_value = stats.mannwhitneyu(pre_covid, covid_period, alternative='two-sided')
        
        # 3. ANOVA: Compare unemployment rates across regions
        regions = self.data['Region'].unique()
        region_groups = [self.data[self.data['Region'] == region]['Estimated Unemployment Rate (%)'].dropna() 
                        for region in regions]
        f_stat, f_p_value = f_oneway(*region_groups)
        
        # 4. Kruskal-Wallis test (non-parametric ANOVA)
        h_stat, h_p_value = stats.kruskal(*region_groups)
        
        # 5. Chi-square test: Test independence between region and area
        contingency_table = pd.crosstab(self.data['Region'], self.data['Area'])
        chi2_stat, chi2_p_value, dof, expected = chi2_contingency(contingency_table)
        
        # Store results
        hypothesis_results = {
            'COVID_Impact_T_Test': {
                'test': 'Independent T-Test',
                'null_hypothesis': 'No difference in unemployment rates before and during COVID',
                'statistic': t_stat,
                'p_value': t_p_value,
                'significant': t_p_value < 0.05
            },
            'COVID_Impact_Mann_Whitney': {
                'test': 'Mann-Whitney U Test',
                'null_hypothesis': 'No difference in unemployment rates before and during COVID',
                'statistic': u_stat,
                'p_value': u_p_value,
                'significant': u_p_value < 0.05
            },
            'Regional_Differences_ANOVA': {
                'test': 'One-Way ANOVA',
                'null_hypothesis': 'No difference in unemployment rates across regions',
                'statistic': f_stat,
                'p_value': f_p_value,
                'significant': f_p_value < 0.05
            },
            'Regional_Differences_Kruskal': {
                'test': 'Kruskal-Wallis Test',
                'null_hypothesis': 'No difference in unemployment rates across regions',
                'statistic': h_stat,
                'p_value': h_p_value,
                'significant': h_p_value < 0.05
            },
            'Region_Area_Independence': {
                'test': 'Chi-Square Test',
                'null_hypothesis': 'Region and Area are independent',
                'statistic': chi2_stat,
                'p_value': chi2_p_value,
                'significant': chi2_p_value < 0.05
            }
        }
        
        # Create visualization for hypothesis tests
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Box plot: COVID impact
        axes[0, 0].boxplot([pre_covid, covid_period], labels=['Pre-COVID', 'During COVID'])
        axes[0, 0].set_title('Unemployment Rate: Pre vs During COVID')
        axes[0, 0].set_ylabel('Unemployment Rate (%)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Box plot: Regional differences
        axes[0, 1].boxplot(region_groups, labels=regions)
        axes[0, 1].set_title('Unemployment Rate by Region')
        axes[0, 1].set_ylabel('Unemployment Rate (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Histogram: Pre-COVID vs During COVID
        axes[1, 0].hist(pre_covid, alpha=0.7, label='Pre-COVID', bins=20)
        axes[1, 0].hist(covid_period, alpha=0.7, label='During COVID', bins=20)
        axes[1, 0].set_title('Distribution: Pre vs During COVID')
        axes[1, 0].set_xlabel('Unemployment Rate (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Contingency table heatmap
        sns.heatmap(contingency_table, annot=True, cmap='Blues', ax=axes[1, 1])
        axes[1, 1].set_title('Region vs Area Contingency Table')
        
        plt.tight_layout()
        plt.savefig('hypothesis_testing.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return hypothesis_results
        
    def time_series_analysis(self):
        """Perform time series analysis"""
        print("Performing time series analysis...")
        
        # Aggregate data by month
        monthly_data = self.data.groupby(self.data['Date'].dt.to_period('M')).agg({
            'Estimated Unemployment Rate (%)': 'mean',
            'Estimated Employed': 'sum',
            'Estimated Labour Participation Rate (%)': 'mean'
        }).reset_index()
        
        monthly_data['Date'] = monthly_data['Date'].astype(str)
        monthly_data['Date'] = pd.to_datetime(monthly_data['Date'])
        monthly_data = monthly_data.set_index('Date')
        
        # Time series decomposition
        decomposition = seasonal_decompose(monthly_data['Estimated Unemployment Rate (%)'], 
                                        model='additive', period=12)
        
        # Stationarity tests
        adf_result = adfuller(monthly_data['Estimated Unemployment Rate (%)'].dropna())
        kpss_result = kpss(monthly_data['Estimated Unemployment Rate (%)'].dropna())
        
        # Autocorrelation analysis
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        # Create visualizations
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        
        # Original time series
        axes[0, 0].plot(monthly_data.index, monthly_data['Estimated Unemployment Rate (%)'])
        axes[0, 0].set_title('Original Time Series: Unemployment Rate')
        axes[0, 0].set_ylabel('Unemployment Rate (%)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Decomposition
        axes[0, 1].plot(decomposition.trend)
        axes[0, 1].set_title('Trend Component')
        axes[0, 1].set_ylabel('Trend')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(decomposition.seasonal)
        axes[1, 0].set_title('Seasonal Component')
        axes[1, 0].set_ylabel('Seasonal')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(decomposition.resid)
        axes[1, 1].set_title('Residual Component')
        axes[1, 1].set_ylabel('Residual')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Autocorrelation plots
        plot_acf(monthly_data['Estimated Unemployment Rate (%)'].dropna(), ax=axes[2, 0])
        axes[2, 0].set_title('Autocorrelation Function (ACF)')
        
        plot_pacf(monthly_data['Estimated Unemployment Rate (%)'].dropna(), ax=axes[2, 1])
        axes[2, 1].set_title('Partial Autocorrelation Function (PACF)')
        
        plt.tight_layout()
        plt.savefig('time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Store results
        time_series_results = {
            'ADF_Test': {
                'statistic': adf_result[0],
                'p_value': adf_result[1],
                'critical_values': adf_result[4],
                'stationary': adf_result[1] < 0.05
            },
            'KPSS_Test': {
                'statistic': kpss_result[0],
                'p_value': kpss_result[1],
                'critical_values': kpss_result[3],
                'stationary': kpss_result[1] > 0.05
            }
        }
        
        return time_series_results, decomposition
        
    def regression_diagnostics(self):
        """Perform regression diagnostics"""
        print("Performing regression diagnostics...")
        
        # Prepare data for regression
        df_clean = self.data.dropna(subset=['Estimated Unemployment Rate (%)', 
                                           'Estimated Employed', 
                                           'Estimated Labour Participation Rate (%)'])
        
        X = df_clean[['Estimated Employed', 'Estimated Labour Participation Rate (%)']]
        y = df_clean['Estimated Unemployment Rate (%)']
        
        # Add constant for statsmodels
        X_with_const = sm.add_constant(X)
        
        # Fit OLS model
        model = sm.OLS(y, X_with_const).fit()
        
        # Diagnostic tests
        # 1. Breusch-Pagan test for heteroscedasticity
        bp_stat, bp_p_value, bp_f_stat, bp_f_p_value = het_breuschpagan(model.resid, X_with_const)
        
        # 2. VIF for multicollinearity
        vif_data = pd.DataFrame()
        vif_data["Variable"] = X_with_const.columns
        vif_data["VIF"] = [variance_inflation_factor(X_with_const.values, i) for i in range(X_with_const.shape[1])]
        
        # 3. Normality of residuals
        residual_normality = stats.shapiro(model.resid)
        
        # Create diagnostic plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Residuals vs Fitted
        axes[0, 0].scatter(model.fittedvalues, model.resid, alpha=0.6)
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        axes[0, 0].set_xlabel('Fitted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Fitted')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Q-Q plot of residuals
        stats.probplot(model.resid, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot of Residuals')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[1, 0].hist(model.resid, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Histogram of Residuals')
        axes[1, 0].grid(True, alpha=0.3)
        
        # VIF plot
        axes[1, 1].bar(vif_data['Variable'], vif_data['VIF'])
        axes[1, 1].set_title('Variance Inflation Factors')
        axes[1, 1].set_ylabel('VIF')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('regression_diagnostics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Store results
        diagnostic_results = {
            'Breusch_Pagan_Test': {
                'statistic': bp_stat,
                'p_value': bp_p_value,
                'heteroscedastic': bp_p_value < 0.05
            },
            'VIF_Analysis': vif_data.to_dict('records'),
            'Residual_Normality': {
                'statistic': residual_normality[0],
                'p_value': residual_normality[1],
                'normal': residual_normality[1] > 0.05
            },
            'Model_Summary': model.summary()
        }
        
        return diagnostic_results
        
    def generate_statistical_report(self):
        """Generate comprehensive statistical report"""
        print("Generating statistical report...")
        
        # Run all analyses
        desc_stats, additional_stats = self.descriptive_statistics()
        normality_results = self.normality_tests()
        pearson_corr, spearman_corr, kendall_corr, correlation_tests = self.correlation_analysis()
        hypothesis_results = self.hypothesis_testing()
        time_series_results, decomposition = self.time_series_analysis()
        diagnostic_results = self.regression_diagnostics()
        
        # Generate report
        report = []
        report.append("STATISTICAL ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Descriptive Statistics
        report.append("DESCRIPTIVE STATISTICS")
        report.append("-" * 25)
        report.append(desc_stats.to_string())
        report.append("")
        
        # Normality Tests
        report.append("NORMALITY TESTS")
        report.append("-" * 20)
        for var, tests in normality_results.items():
            report.append(f"\n{var}:")
            for test_name, result in tests.items():
                if test_name == 'Anderson-Darling':
                    report.append(f"  {test_name}: Statistic = {result['statistic']:.4f}")
                else:
                    report.append(f"  {test_name}: Statistic = {result['statistic']:.4f}, p-value = {result['p_value']:.4f}")
        report.append("")
        
        # Hypothesis Testing Results
        report.append("HYPOTHESIS TESTING RESULTS")
        report.append("-" * 30)
        for test_name, result in hypothesis_results.items():
            report.append(f"\n{test_name}:")
            report.append(f"  Test: {result['test']}")
            report.append(f"  Null Hypothesis: {result['null_hypothesis']}")
            report.append(f"  Statistic: {result['statistic']:.4f}")
            report.append(f"  p-value: {result['p_value']:.4f}")
            report.append(f"  Significant: {result['significant']}")
        report.append("")
        
        # Time Series Analysis
        report.append("TIME SERIES ANALYSIS")
        report.append("-" * 25)
        report.append(f"ADF Test - Stationary: {time_series_results['ADF_Test']['stationary']}")
        report.append(f"KPSS Test - Stationary: {time_series_results['KPSS_Test']['stationary']}")
        report.append("")
        
        # Regression Diagnostics
        report.append("REGRESSION DIAGNOSTICS")
        report.append("-" * 25)
        report.append(f"Heteroscedasticity (Breusch-Pagan): {diagnostic_results['Breusch_Pagan_Test']['heteroscedastic']}")
        report.append(f"Residual Normality: {diagnostic_results['Residual_Normality']['normal']}")
        report.append("")
        
        # Save report
        with open('statistical_analysis_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("Statistical analysis report saved as 'statistical_analysis_report.txt'")
        
        return '\n'.join(report)

def run_statistical_analysis(data):
    """Run complete statistical analysis"""
    print("STATISTICAL ANALYSIS")
    print("=" * 50)
    
    # Initialize statistical analyzer
    stat_analyzer = StatisticalAnalyzer(data)
    
    # Generate comprehensive report
    report = stat_analyzer.generate_statistical_report()
    
    print("\nStatistical Analysis Completed!")
    print("Generated files:")
    print("- descriptive_statistics.png")
    print("- normality_tests.png")
    print("- correlation_analysis.png")
    print("- hypothesis_testing.png")
    print("- time_series_analysis.png")
    print("- regression_diagnostics.png")
    print("- statistical_analysis_report.txt")
    
    return stat_analyzer 