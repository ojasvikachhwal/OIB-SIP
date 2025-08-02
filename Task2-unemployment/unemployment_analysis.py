#!/usr/bin/env python3
"""
Comprehensive Unemployment Analysis Project
==========================================

This project analyzes unemployment data in India, focusing on the impact of COVID-19.
It includes data preprocessing, exploratory data analysis, statistical analysis,
machine learning models, and interactive visualizations.

Author: Data Science Project
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import MarkerCluster
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class UnemploymentAnalyzer:
    """
    Main class for unemployment data analysis
    """
    
    def __init__(self):
        """Initialize the analyzer with data loading and preprocessing"""
        self.df1 = None
        self.df2 = None
        self.combined_df = None
        self.load_data()
        self.preprocess_data()
        
    def load_data(self):
        """Load unemployment datasets"""
        print("Loading unemployment datasets...")
        
        # Load first dataset
        self.df1 = pd.read_csv('Unemployment in India.csv')
        print(f"Dataset 1 loaded: {self.df1.shape}")
        
        # Load second dataset
        self.df2 = pd.read_csv('Unemployment_Rate_upto_11_2020.csv')
        print(f"Dataset 2 loaded: {self.df2.shape}")
        
        print("Data loading completed!")
        
    def preprocess_data(self):
        """Preprocess and clean the data"""
        print("Preprocessing data...")
        
        # Clean column names
        self.df1.columns = self.df1.columns.str.strip()
        self.df2.columns = self.df2.columns.str.strip()
        
        # Convert date columns to datetime
        self.df1['Date'] = pd.to_datetime(self.df1['Date'], format='%d-%m-%Y')
        self.df2['Date'] = pd.to_datetime(self.df2['Date'], format='%d-%m-%Y')
        
        # Handle missing values
        self.df1 = self.df1.dropna()
        self.df2 = self.df2.dropna()
        
        # Remove duplicates
        self.df1 = self.df1.drop_duplicates()
        self.df2 = self.df2.drop_duplicates()
        
        # Combine datasets
        self.combine_datasets()
        
        print("Data preprocessing completed!")
        
    def combine_datasets(self):
        """Combine both datasets for comprehensive analysis"""
        # Create a unified dataset
        df1_clean = self.df1[['Region', 'Date', 'Estimated Unemployment Rate (%)', 
                             'Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Area']].copy()
        
        df2_clean = self.df2[['Region', 'Date', 'Estimated Unemployment Rate (%)', 
                             'Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Region.1', 
                             'longitude', 'latitude']].copy()
        
        # Rename columns for consistency
        df2_clean = df2_clean.rename(columns={'Region.1': 'Area'})
        
        # Combine datasets
        self.combined_df = pd.concat([df1_clean, df2_clean], ignore_index=True)
        
        # Remove duplicates based on Region, Date, and Area
        self.combined_df = self.combined_df.drop_duplicates(subset=['Region', 'Date', 'Area'])
        
        # Sort by date
        self.combined_df = self.combined_df.sort_values('Date')
        
        print(f"Combined dataset shape: {self.combined_df.shape}")
        
    def basic_statistics(self):
        """Generate basic statistics of the dataset"""
        print("\n" + "="*50)
        print("BASIC STATISTICS")
        print("="*50)
        
        print(f"Total number of records: {len(self.combined_df)}")
        print(f"Date range: {self.combined_df['Date'].min()} to {self.combined_df['Date'].max()}")
        print(f"Number of regions: {self.combined_df['Region'].nunique()}")
        print(f"Number of areas: {self.combined_df['Area'].nunique()}")
        
        print("\nUnemployment Rate Statistics:")
        print(self.combined_df['Estimated Unemployment Rate (%)'].describe())
        
        print("\nLabour Participation Rate Statistics:")
        print(self.combined_df['Estimated Labour Participation Rate (%)'].describe())
        
        print("\nEmployment Statistics:")
        print(self.combined_df['Estimated Employed'].describe())
        
    def covid_impact_analysis(self):
        """Analyze the impact of COVID-19 on unemployment"""
        print("\n" + "="*50)
        print("COVID-19 IMPACT ANALYSIS")
        print("="*50)
        
        # Define COVID-19 period (March 2020 onwards)
        covid_start = pd.to_datetime('2020-03-01')
        
        # Pre-COVID period (before March 2020)
        pre_covid = self.combined_df[self.combined_df['Date'] < covid_start]
        covid_period = self.combined_df[self.combined_df['Date'] >= covid_start]
        
        print(f"Pre-COVID records: {len(pre_covid)}")
        print(f"COVID period records: {len(covid_period)}")
        
        # Calculate average unemployment rates
        pre_covid_avg = pre_covid['Estimated Unemployment Rate (%)'].mean()
        covid_avg = covid_period['Estimated Unemployment Rate (%)'].mean()
        
        print(f"\nAverage Unemployment Rate:")
        print(f"Pre-COVID: {pre_covid_avg:.2f}%")
        print(f"During COVID: {covid_avg:.2f}%")
        print(f"Change: {covid_avg - pre_covid_avg:.2f} percentage points")
        print(f"Percentage increase: {((covid_avg - pre_covid_avg) / pre_covid_avg * 100):.1f}%")
        
        return pre_covid, covid_period
        
    def regional_analysis(self):
        """Analyze unemployment by region"""
        print("\n" + "="*50)
        print("REGIONAL ANALYSIS")
        print("="*50)
        
        # Average unemployment by region
        regional_stats = self.combined_df.groupby('Region')['Estimated Unemployment Rate (%)'].agg([
            'mean', 'std', 'min', 'max', 'count'
        ]).round(2)
        
        regional_stats = regional_stats.sort_values('mean', ascending=False)
        
        print("Regional Unemployment Statistics:")
        print(regional_stats)
        
        return regional_stats
        
    def temporal_analysis(self):
        """Analyze unemployment trends over time"""
        print("\n" + "="*50)
        print("TEMPORAL ANALYSIS")
        print("="*50)
        
        # Monthly averages
        monthly_stats = self.combined_df.groupby(self.combined_df['Date'].dt.to_period('M')).agg({
            'Estimated Unemployment Rate (%)': ['mean', 'std'],
            'Estimated Labour Participation Rate (%)': 'mean',
            'Estimated Employed': 'sum'
        }).round(2)
        
        print("Monthly Unemployment Statistics:")
        print(monthly_stats)
        
        return monthly_stats
        
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)
        
        # Set up the plotting style
        plt.rcParams['figure.figsize'] = (15, 10)
        
        # 1. Unemployment Rate Over Time
        self.plot_unemployment_trend()
        
        # 2. Regional Comparison
        self.plot_regional_comparison()
        
        # 3. COVID-19 Impact
        self.plot_covid_impact()
        
        # 4. Correlation Analysis
        self.plot_correlation_matrix()
        
        # 5. Geographic Distribution
        self.plot_geographic_distribution()
        
        # 6. Interactive Plotly Charts
        self.create_interactive_charts()
        
    def plot_unemployment_trend(self):
        """Plot unemployment rate trends over time"""
        plt.figure(figsize=(16, 8))
        
        # Monthly average unemployment rate
        monthly_avg = self.combined_df.groupby(self.combined_df['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean()
        
        plt.plot(monthly_avg.index.astype(str), monthly_avg.values, 
                marker='o', linewidth=2, markersize=6)
        
        # Add COVID-19 marker
        covid_date = pd.to_datetime('2020-03-01')
        plt.axvline(x=covid_date, color='red', linestyle='--', alpha=0.7, 
                   label='COVID-19 Start (March 2020)')
        
        plt.title('Unemployment Rate Trend in India (2019-2020)', fontsize=16, fontweight='bold')
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Average Unemployment Rate (%)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('unemployment_trend.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_regional_comparison(self):
        """Plot regional unemployment comparison"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Average unemployment by region
        regional_avg = self.combined_df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
        
        # Bar plot
        bars = ax1.bar(range(len(regional_avg)), regional_avg.values, 
                      color=plt.cm.viridis(np.linspace(0, 1, len(regional_avg))))
        ax1.set_title('Average Unemployment Rate by Region', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Region', fontsize=12)
        ax1.set_ylabel('Unemployment Rate (%)', fontsize=12)
        ax1.set_xticks(range(len(regional_avg)))
        ax1.set_xticklabels(regional_avg.index, rotation=45, ha='right')
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # Box plot
        self.combined_df.boxplot(column='Estimated Unemployment Rate (%)', by='Region', ax=ax2)
        ax2.set_title('Unemployment Rate Distribution by Region', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Region', fontsize=12)
        ax2.set_ylabel('Unemployment Rate (%)', fontsize=12)
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('regional_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_covid_impact(self):
        """Plot COVID-19 impact analysis"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
        
        # Define COVID periods
        covid_start = pd.to_datetime('2020-03-01')
        pre_covid = self.combined_df[self.combined_df['Date'] < covid_start]
        covid_period = self.combined_df[self.combined_df['Date'] >= covid_start]
        
        # 1. Before vs After COVID
        periods = ['Pre-COVID', 'During COVID']
        unemployment_rates = [pre_covid['Estimated Unemployment Rate (%)'].mean(),
                            covid_period['Estimated Unemployment Rate (%)'].mean()]
        
        bars = ax1.bar(periods, unemployment_rates, color=['lightblue', 'lightcoral'])
        ax1.set_title('Average Unemployment Rate: Pre vs During COVID', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Unemployment Rate (%)', fontsize=12)
        
        # Add value labels
        for bar, rate in zip(bars, unemployment_rates):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # 2. Monthly comparison
        monthly_pre = pre_covid.groupby(pre_covid['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean()
        monthly_covid = covid_period.groupby(covid_period['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean()
        
        ax2.plot(monthly_pre.index.astype(str), monthly_pre.values, 
                marker='o', label='Pre-COVID', linewidth=2)
        ax2.plot(monthly_covid.index.astype(str), monthly_covid.values, 
                marker='s', label='During COVID', linewidth=2, color='red')
        ax2.set_title('Monthly Unemployment Rate Comparison', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Month', fontsize=12)
        ax2.set_ylabel('Unemployment Rate (%)', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Regional impact
        regional_impact = self.combined_df.groupby(['Region', 
            (self.combined_df['Date'] >= covid_start).map({True: 'During COVID', False: 'Pre-COVID'})])[
            'Estimated Unemployment Rate (%)'].mean().unstack()
        
        regional_impact.plot(kind='bar', ax=ax3, color=['lightblue', 'lightcoral'])
        ax3.set_title('Regional Unemployment: Pre vs During COVID', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Region', fontsize=12)
        ax3.set_ylabel('Unemployment Rate (%)', fontsize=12)
        ax3.legend()
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Employment vs Unemployment correlation
        ax4.scatter(self.combined_df['Estimated Employed'], 
                   self.combined_df['Estimated Unemployment Rate (%)'], 
                   alpha=0.6, c=self.combined_df['Date'].dt.month, cmap='viridis')
        ax4.set_title('Employment vs Unemployment Rate', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Estimated Employed', fontsize=12)
        ax4.set_ylabel('Unemployment Rate (%)', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('covid_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_correlation_matrix(self):
        """Plot correlation matrix of numerical variables"""
        # Select numerical columns
        numerical_cols = ['Estimated Unemployment Rate (%)', 
                         'Estimated Employed', 
                         'Estimated Labour Participation Rate (%)']
        
        correlation_matrix = self.combined_df[numerical_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        plt.title('Correlation Matrix of Unemployment Variables', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_geographic_distribution(self):
        """Plot geographic distribution of unemployment"""
        # Use the second dataset which has coordinates
        if 'longitude' in self.df2.columns and 'latitude' in self.df2.columns:
            # Create a map
            india_map = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
            
            # Add markers for each region
            for idx, row in self.df2.groupby('Region').agg({
                'longitude': 'first', 'latitude': 'first',
                'Estimated Unemployment Rate (%)': 'mean'
            }).iterrows():
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=row['Estimated Unemployment Rate (%)'] * 2,
                    popup=f"{idx}<br>Unemployment: {row['Estimated Unemployment Rate (%)']:.1f}%",
                    color='red',
                    fill=True,
                    fillColor='red',
                    fillOpacity=0.7
                ).add_to(india_map)
            
            india_map.save('unemployment_map.html')
            print("Geographic map saved as 'unemployment_map.html'")
            
    def create_interactive_charts(self):
        """Create interactive Plotly charts"""
        print("Creating interactive charts...")
        
        # 1. Interactive unemployment trend
        monthly_avg = self.combined_df.groupby(self.combined_df['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean().reset_index()
        monthly_avg['Date'] = monthly_avg['Date'].astype(str)
        
        fig1 = px.line(monthly_avg, x='Date', y='Estimated Unemployment Rate (%)',
                      title='Interactive Unemployment Rate Trend in India (2019-2020)',
                      markers=True)
        fig1.add_vline(x='2020-03', line_dash="dash", line_color="red",
                      annotation_text="COVID-19 Start")
        fig1.update_layout(xaxis_title="Month", yaxis_title="Unemployment Rate (%)")
        fig1.write_html('interactive_unemployment_trend.html')
        
        # 2. Regional comparison
        regional_avg = self.combined_df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().reset_index()
        regional_avg = regional_avg.sort_values('Estimated Unemployment Rate (%)', ascending=True)
        
        fig2 = px.bar(regional_avg, x='Estimated Unemployment Rate (%)', y='Region',
                     title='Average Unemployment Rate by Region',
                     orientation='h')
        fig2.update_layout(xaxis_title="Unemployment Rate (%)", yaxis_title="Region")
        fig2.write_html('interactive_regional_comparison.html')
        
        # 3. Scatter plot with size
        fig3 = px.scatter(self.combined_df, x='Estimated Employed', 
                         y='Estimated Unemployment Rate (%)',
                         size='Estimated Labour Participation Rate (%)',
                         color='Region', hover_data=['Date'],
                         title='Employment vs Unemployment Rate by Region')
        fig3.update_layout(xaxis_title="Estimated Employed", 
                          yaxis_title="Unemployment Rate (%)")
        fig3.write_html('interactive_scatter_plot.html')
        
        print("Interactive charts saved as HTML files!")
        
    def generate_report(self):
        """Generate a comprehensive analysis report"""
        print("\n" + "="*50)
        print("GENERATING ANALYSIS REPORT")
        print("="*50)
        
        report = []
        report.append("UNEMPLOYMENT ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Dataset Overview
        report.append("DATASET OVERVIEW")
        report.append("-" * 20)
        report.append(f"Total records: {len(self.combined_df)}")
        report.append(f"Date range: {self.combined_df['Date'].min().strftime('%Y-%m-%d')} to {self.combined_df['Date'].max().strftime('%Y-%m-%d')}")
        report.append(f"Number of regions: {self.combined_df['Region'].nunique()}")
        report.append(f"Number of areas: {self.combined_df['Area'].nunique()}")
        report.append("")
        
        # Key Findings
        report.append("KEY FINDINGS")
        report.append("-" * 20)
        
        # COVID-19 Impact
        covid_start = pd.to_datetime('2020-03-01')
        pre_covid = self.combined_df[self.combined_df['Date'] < covid_start]
        covid_period = self.combined_df[self.combined_df['Date'] >= covid_start]
        
        pre_covid_avg = pre_covid['Estimated Unemployment Rate (%)'].mean()
        covid_avg = covid_period['Estimated Unemployment Rate (%)'].mean()
        increase = covid_avg - pre_covid_avg
        
        report.append(f"1. COVID-19 Impact:")
        report.append(f"   - Pre-COVID average unemployment: {pre_covid_avg:.2f}%")
        report.append(f"   - During COVID average unemployment: {covid_avg:.2f}%")
        report.append(f"   - Increase: {increase:.2f} percentage points")
        report.append(f"   - Percentage increase: {(increase/pre_covid_avg*100):.1f}%")
        report.append("")
        
        # Regional Analysis
        regional_stats = self.combined_df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
        report.append("2. Regional Analysis:")
        report.append(f"   - Highest unemployment: {regional_stats.index[0]} ({regional_stats.iloc[0]:.2f}%)")
        report.append(f"   - Lowest unemployment: {regional_stats.index[-1]} ({regional_stats.iloc[-1]:.2f}%)")
        report.append("")
        
        # Temporal Trends
        report.append("3. Temporal Trends:")
        monthly_stats = self.combined_df.groupby(self.combined_df['Date'].dt.to_period('M'))['Estimated Unemployment Rate (%)'].mean()
        report.append(f"   - Peak unemployment month: {monthly_stats.idxmax()} ({monthly_stats.max():.2f}%)")
        report.append(f"   - Lowest unemployment month: {monthly_stats.idxmin()} ({monthly_stats.min():.2f}%)")
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 20)
        report.append("1. Focus on regions with highest unemployment rates for targeted interventions")
        report.append("2. Implement policies to support labor force participation")
        report.append("3. Develop region-specific employment generation programs")
        report.append("4. Monitor and address seasonal unemployment patterns")
        report.append("5. Strengthen social safety nets for vulnerable populations")
        
        # Save report
        with open('unemployment_analysis_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("Analysis report saved as 'unemployment_analysis_report.txt'")
        
        return '\n'.join(report)

def main():
    """Main function to run the unemployment analysis"""
    print("UNEMPLOYMENT ANALYSIS PROJECT")
    print("=" * 50)
    print("Analyzing unemployment data in India with focus on COVID-19 impact")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = UnemploymentAnalyzer()
    
    # Run analysis
    analyzer.basic_statistics()
    analyzer.covid_impact_analysis()
    analyzer.regional_analysis()
    analyzer.temporal_analysis()
    
    # Create visualizations
    analyzer.create_visualizations()
    
    # Generate report
    report = analyzer.generate_report()
    
    print("\n" + "="*50)
    print("ANALYSIS COMPLETED!")
    print("="*50)
    print("Generated files:")
    print("- unemployment_trend.png")
    print("- regional_comparison.png")
    print("- covid_impact_analysis.png")
    print("- correlation_matrix.png")
    print("- unemployment_map.html")
    print("- interactive_unemployment_trend.html")
    print("- interactive_regional_comparison.html")
    print("- interactive_scatter_plot.html")
    print("- unemployment_analysis_report.txt")
    print("\nCheck the generated files for detailed analysis and visualizations!")

if __name__ == "__main__":
    main() 