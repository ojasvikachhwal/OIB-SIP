#!/usr/bin/env python3
"""
Interactive Streamlit Web Application for Unemployment Analysis
============================================================

This module creates an interactive web application using Streamlit
for exploring unemployment data with various visualizations and analysis tools.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import folium_static
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Unemployment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

class UnemploymentDashboard:
    """
    Interactive dashboard for unemployment analysis
    """
    
    def __init__(self):
        """Initialize the dashboard"""
        self.load_data()
        
    def load_data(self):
        """Load and preprocess data"""
        # Load datasets
        df1 = pd.read_csv('Unemployment in India.csv')
        df2 = pd.read_csv('Unemployment_Rate_upto_11_2020.csv')

        # Clean and preprocess
        df1.columns = df1.columns.str.strip()
        df2.columns = df2.columns.str.strip()

        # Strip whitespace from date strings
        df1['Date'] = df1['Date'].astype(str).str.strip()
        df2['Date'] = df2['Date'].astype(str).str.strip()

        # Use format='mixed' to handle inconsistent date formats
        df1['Date'] = pd.to_datetime(df1['Date'], format='mixed', dayfirst=True, errors='coerce')
        df2['Date'] = pd.to_datetime(df2['Date'], format='mixed', dayfirst=True, errors='coerce')
        
        # Combine datasets
        df1_clean = df1[['Region', 'Date', 'Estimated Unemployment Rate (%)', 
                        'Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Area']].copy()
        
        df2_clean = df2[['Region', 'Date', 'Estimated Unemployment Rate (%)', 
                        'Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Region.1', 
                        'longitude', 'latitude']].copy()
        
        df2_clean = df2_clean.rename(columns={'Region.1': 'Area'})
        
        self.data = pd.concat([df1_clean, df2_clean], ignore_index=True)
        self.data = self.data.drop_duplicates(subset=['Region', 'Date', 'Area'])
        self.data = self.data.sort_values('Date')
        
        # Add temporal features
        self.data['Year'] = self.data['Date'].dt.year
        self.data['Month'] = self.data['Date'].dt.month
        self.data['Quarter'] = self.data['Date'].dt.quarter
        self.data['COVID_Period'] = (self.data['Date'] >= pd.to_datetime('2020-03-01')).astype(int)
        
    def main_dashboard(self):
        """Main dashboard interface"""
        st.title("📊 Unemployment Analysis Dashboard")
        st.markdown("### Comprehensive Analysis of Unemployment Data in India (2019-2020)")
        
        # Sidebar
        st.sidebar.header("📋 Navigation")
        page = st.sidebar.selectbox(
            "Choose a page:",
            ["🏠 Overview", "📈 Trends Analysis", "🗺️ Regional Analysis", 
             "🦠 COVID-19 Impact", "🔍 Statistical Analysis", "📊 Interactive Charts"]
        )
        
        if page == "🏠 Overview":
            self.overview_page()
        elif page == "📈 Trends Analysis":
            self.trends_page()
        elif page == "🗺️ Regional Analysis":
            self.regional_page()
        elif page == "🦠 COVID-19 Impact":
            self.covid_page()
        elif page == "🔍 Statistical Analysis":
            self.statistical_page()
        elif page == "📊 Interactive Charts":
            self.interactive_page()
            
    def overview_page(self):
        """Overview page with key metrics"""
        st.header("🏠 Dashboard Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Records",
                value=f"{len(self.data):,}",
                delta=None
            )
            
        with col2:
            avg_unemployment = self.data['Estimated Unemployment Rate (%)'].mean()
            st.metric(
                label="Average Unemployment Rate",
                value=f"{avg_unemployment:.2f}%",
                delta=None
            )
            
        with col3:
            total_regions = self.data['Region'].nunique()
            st.metric(
                label="Number of Regions",
                value=total_regions,
                delta=None
            )
            
        with col4:
            date_range = f"{self.data['Date'].min().strftime('%Y-%m')} to {self.data['Date'].max().strftime('%Y-%m')}"
            st.metric(
                label="Date Range",
                value=date_range,
                delta=None
            )
        
        # Data summary
        st.subheader("📋 Data Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dataset Information:**")
            st.write(f"- Total observations: {len(self.data):,}")
            st.write(f"- Date range: {self.data['Date'].min().strftime('%Y-%m-%d')} to {self.data['Date'].max().strftime('%Y-%m-%d')}")
            st.write(f"- Number of regions: {self.data['Region'].nunique()}")
            st.write(f"- Number of areas: {self.data['Area'].nunique()}")
            
        with col2:
            st.write("**Variable Descriptions:**")
            st.write("- **Region**: State/Union Territory")
            st.write("- **Date**: Observation date")
            st.write("- **Estimated Unemployment Rate (%)**: Unemployment percentage")
            st.write("- **Estimated Employed**: Number of employed people")
            st.write("- **Estimated Labour Participation Rate (%)**: Labor force participation")
            st.write("- **Area**: Rural/Urban classification")
        
        # Quick statistics
        st.subheader("📊 Quick Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Unemployment Rate Statistics:**")
            unemployment_stats = self.data['Estimated Unemployment Rate (%)'].describe()
            st.dataframe(unemployment_stats)
            
        with col2:
            st.write("**Labour Participation Rate Statistics:**")
            participation_stats = self.data['Estimated Labour Participation Rate (%)'].describe()
            st.dataframe(participation_stats)
            
        # Sample data
        st.subheader("📄 Sample Data")
        st.dataframe(self.data.head(10))
        
    def trends_page(self):
        """Trends analysis page"""
        st.header("📈 Unemployment Trends Analysis")
        
        # Time series analysis
        st.subheader("📅 Time Series Analysis")
        
        # Monthly trends
        monthly_data = self.data.groupby(self.data['Date'].dt.to_period('M')).agg({
            'Estimated Unemployment Rate (%)': ['mean', 'std'],
            'Estimated Employed': 'sum',
            'Estimated Labour Participation Rate (%)': 'mean'
        }).reset_index()
        
        monthly_data.columns = ['Date', 'Unemployment_Mean', 'Unemployment_Std', 
                              'Total_Employed', 'Participation_Mean']
        monthly_data['Date'] = monthly_data['Date'].astype(str)
        monthly_data['Date'] = pd.to_datetime(monthly_data['Date'])
        
        # Unemployment trend
        fig1 = px.line(monthly_data, x='Date', y='Unemployment_Mean',
                      title='Monthly Average Unemployment Rate Trend',
                      labels={'Unemployment_Mean': 'Unemployment Rate (%)', 'Date': 'Month'})

        # Use the closest matching date from monthly_data for the vline
        covid_start = pd.Timestamp('2020-03-01')
        # Find the closest date in monthly_data['Date']
        closest_idx = monthly_data['Date'].searchsorted(covid_start)
        if closest_idx < len(monthly_data):
            closest_date = monthly_data['Date'].iloc[closest_idx]
        else:
            closest_date = monthly_data['Date'].iloc[-1]  # Use last date if not found
        
        # Add vertical line using add_shape instead of add_vline to avoid timestamp issues
        fig1.add_shape(
            type="line",
            x0=closest_date,
            x1=closest_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="red", width=2, dash="dash")
        )
        
        # Add annotation for COVID-19 start
        fig1.add_annotation(
            x=closest_date,
            y=0.95,
            yref="paper",
            text="COVID-19 Start",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="red",
            ax=40,
            ay=-30
        )
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Employment and participation trends
        col1, col2 = st.columns(2)
        
        with col1:
            fig2 = px.line(monthly_data, x='Date', y='Total_Employed',
                          title='Total Employment Trend',
                          labels={'Total_Employed': 'Total Employed', 'Date': 'Month'})
            st.plotly_chart(fig2, use_container_width=True)
            
        with col2:
            fig3 = px.line(monthly_data, x='Date', y='Participation_Mean',
                          title='Labour Participation Rate Trend',
                          labels={'Participation_Mean': 'Participation Rate (%)', 'Date': 'Month'})
            st.plotly_chart(fig3, use_container_width=True)
        
        # Seasonal analysis
        st.subheader("🌤️ Seasonal Analysis")
        
        # Monthly patterns
        monthly_patterns = self.data.groupby('Month')['Estimated Unemployment Rate (%)'].mean().reset_index()
        
        fig4 = px.bar(monthly_patterns, x='Month', y='Estimated Unemployment Rate (%)',
                     title='Average Unemployment Rate by Month',
                     labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
        fig4.update_xaxes(tickmode='linear', tick0=1, dtick=1)
        
        st.plotly_chart(fig4, use_container_width=True)
        
        # Quarterly analysis
        quarterly_data = self.data.groupby(['Year', 'Quarter'])['Estimated Unemployment Rate (%)'].mean().reset_index()
        
        fig5 = px.bar(quarterly_data, x='Quarter', y='Estimated Unemployment Rate (%)',
                     color='Year', title='Unemployment Rate by Quarter and Year',
                     labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
        fig5.update_xaxes(tickmode='linear', tick0=1, dtick=1)
        
        st.plotly_chart(fig5, use_container_width=True)
        
    def regional_page(self):
        """Regional analysis page"""
        st.header("🗺️ Regional Analysis")
        
        # Regional comparison
        st.subheader("🏛️ Regional Comparison")
        
        # Average unemployment by region
        regional_stats = self.data.groupby('Region').agg({
            'Estimated Unemployment Rate (%)': ['mean', 'std', 'min', 'max'],
            'Estimated Employed': 'mean',
            'Estimated Labour Participation Rate (%)': 'mean'
        }).round(2)
        
        regional_stats.columns = ['Unemployment_Mean', 'Unemployment_Std', 'Unemployment_Min', 
                                'Unemployment_Max', 'Employment_Mean', 'Participation_Mean']
        regional_stats = regional_stats.sort_values('Unemployment_Mean', ascending=False)
        
        # Regional unemployment bar chart
        fig1 = px.bar(regional_stats.reset_index(), x='Region', y='Unemployment_Mean',
                     title='Average Unemployment Rate by Region',
                     labels={'Unemployment_Mean': 'Unemployment Rate (%)'})
        fig1.update_xaxes(tickangle=45)
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Regional statistics table
        st.subheader("📊 Regional Statistics")
        st.dataframe(regional_stats)
        
        # Regional comparison with filters
        st.subheader("🔍 Regional Comparison with Filters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_regions = st.multiselect(
                "Select regions to compare:",
                options=self.data['Region'].unique(),
                default=self.data['Region'].unique()[:5]
            )
            
        with col2:
            selected_area = st.selectbox(
                "Select area type:",
                options=['All', 'Rural', 'Urban']
            )
        
        # Filter data
        filtered_data = self.data[self.data['Region'].isin(selected_regions)]
        if selected_area != 'All':
            filtered_data = filtered_data[filtered_data['Area'] == selected_area]
        
        # Regional trends
        if len(filtered_data) > 0:
            regional_trends = filtered_data.groupby(['Region', filtered_data['Date'].dt.to_period('M')])[
                'Estimated Unemployment Rate (%)'].mean().reset_index()
            regional_trends['Date'] = regional_trends['Date'].astype(str)
            regional_trends['Date'] = pd.to_datetime(regional_trends['Date'])
            
            fig2 = px.line(regional_trends, x='Date', y='Estimated Unemployment Rate (%)',
                          color='Region', title=f'Regional Unemployment Trends ({selected_area})',
                          labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
            
            st.plotly_chart(fig2, use_container_width=True)
        
        # Geographic visualization
        st.subheader("🗺️ Geographic Distribution")
        
        # Create a simple map using plotly
        if 'longitude' in self.data.columns and 'latitude' in self.data.columns:
            map_data = self.data.groupby('Region').agg({
                'longitude': 'first',
                'latitude': 'first',
                'Estimated Unemployment Rate (%)': 'mean'
            }).reset_index()
            
            fig3 = px.scatter_mapbox(map_data, 
                                   lat='latitude', lon='longitude',
                                   size='Estimated Unemployment Rate (%)',
                                   hover_name='Region',
                                   hover_data=['Estimated Unemployment Rate (%)'],
                                   title='Geographic Distribution of Unemployment',
                                   mapbox_style='open-street-map')
            
            st.plotly_chart(fig3, use_container_width=True)
        
    def covid_page(self):
        """COVID-19 impact analysis page"""
        st.header("🦠 COVID-19 Impact Analysis")
        
        # COVID-19 impact overview
        st.subheader("📊 COVID-19 Impact Overview")
        
        # Define COVID periods
        covid_start = pd.to_datetime('2020-03-01')
        pre_covid = self.data[self.data['Date'] < covid_start]
        covid_period = self.data[self.data['Date'] >= covid_start]
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            pre_covid_avg = pre_covid['Estimated Unemployment Rate (%)'].mean()
            st.metric(
                label="Pre-COVID Average",
                value=f"{pre_covid_avg:.2f}%",
                delta=None
            )
            
        with col2:
            covid_avg = covid_period['Estimated Unemployment Rate (%)'].mean()
            st.metric(
                label="During COVID Average",
                value=f"{covid_avg:.2f}%",
                delta=None
            )
            
        with col3:
            increase = covid_avg - pre_covid_avg
            st.metric(
                label="Increase",
                value=f"{increase:.2f}%",
                delta=f"{increase:.2f}%"
            )
            
        with col4:
            percentage_increase = (increase / pre_covid_avg) * 100
            st.metric(
                label="Percentage Increase",
                value=f"{percentage_increase:.1f}%",
                delta=f"{percentage_increase:.1f}%"
            )
        
        # Before vs After COVID comparison
        st.subheader("📈 Before vs After COVID Comparison")
        
        # Monthly comparison
        monthly_pre = pre_covid.groupby(pre_covid['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean().reset_index()
        monthly_pre['Period'] = 'Pre-COVID'
        
        monthly_covid = covid_period.groupby(covid_period['Date'].dt.to_period('M'))[
            'Estimated Unemployment Rate (%)'].mean().reset_index()
        monthly_covid['Period'] = 'During COVID'
        
        monthly_comparison = pd.concat([monthly_pre, monthly_covid])
        monthly_comparison['Date'] = monthly_comparison['Date'].astype(str)
        monthly_comparison['Date'] = pd.to_datetime(monthly_comparison['Date'])
        
        fig1 = px.line(monthly_comparison, x='Date', y='Estimated Unemployment Rate (%)',
                      color='Period', title='Unemployment Rate: Pre vs During COVID',
                      labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Regional COVID impact
        st.subheader("🏛️ Regional COVID Impact")
        
        regional_covid = self.data.groupby(['Region', 'COVID_Period'])['Estimated Unemployment Rate (%)'].mean().unstack()
        regional_covid.columns = ['Pre-COVID', 'During COVID']
        regional_covid['Increase'] = regional_covid['During COVID'] - regional_covid['Pre-COVID']
        regional_covid = regional_covid.sort_values('Increase', ascending=False)
        
        fig2 = px.bar(regional_covid.reset_index(), x='Region', y='Increase',
                     title='Increase in Unemployment Rate by Region (COVID Impact)',
                     labels={'Increase': 'Increase in Unemployment Rate (%)'})
        fig2.update_xaxes(tickangle=45)
        
        st.plotly_chart(fig2, use_container_width=True)
        
        # Regional comparison table
        st.subheader("📊 Regional COVID Impact Statistics")
        st.dataframe(regional_covid.round(2))
        
        # Employment vs Unemployment during COVID
        st.subheader("💼 Employment vs Unemployment During COVID")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pre-COVID scatter
            fig3 = px.scatter(pre_covid, x='Estimated Employed', 
                            y='Estimated Unemployment Rate (%)',
                            title='Pre-COVID: Employment vs Unemployment',
                            labels={'Estimated Employed': 'Estimated Employed',
                                   'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
            st.plotly_chart(fig3, use_container_width=True)
            
        with col2:
            # During COVID scatter
            fig4 = px.scatter(covid_period, x='Estimated Employed', 
                            y='Estimated Unemployment Rate (%)',
                            title='During COVID: Employment vs Unemployment',
                            labels={'Estimated Employed': 'Estimated Employed',
                                   'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
            st.plotly_chart(fig4, use_container_width=True)
        
    def statistical_page(self):
        """Statistical analysis page"""
        st.header("🔍 Statistical Analysis")
        
        # Correlation analysis
        st.subheader("📊 Correlation Analysis")
        
        numerical_cols = ['Estimated Unemployment Rate (%)', 
                         'Estimated Employed', 
                         'Estimated Labour Participation Rate (%)']
        
        correlation_matrix = self.data[numerical_cols].corr()
        
        fig1 = px.imshow(correlation_matrix, 
                        title='Correlation Matrix of Key Variables',
                        color_continuous_scale='RdBu',
                        aspect='auto')
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Correlation details
        st.write("**Correlation Details:**")
        for i, col1 in enumerate(numerical_cols):
            for j, col2 in enumerate(numerical_cols):
                if i < j:
                    corr_value = correlation_matrix.loc[col1, col2]
                    st.write(f"- {col1} vs {col2}: {corr_value:.3f}")
        
        # Distribution analysis
        st.subheader("📈 Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig2 = px.histogram(self.data, x='Estimated Unemployment Rate (%)',
                              title='Distribution of Unemployment Rate',
                              nbins=30)
            st.plotly_chart(fig2, use_container_width=True)
            
        with col2:
            fig3 = px.box(self.data, x='Area', y='Estimated Unemployment Rate (%)',
                         title='Unemployment Rate by Area Type')
            st.plotly_chart(fig3, use_container_width=True)
        
        # Statistical tests
        st.subheader("🧪 Statistical Tests")
        
        # T-test for COVID impact
        covid_start = pd.to_datetime('2020-03-01')
        pre_covid = self.data[self.data['Date'] < covid_start]['Estimated Unemployment Rate (%)'].dropna()
        covid_period = self.data[self.data['Date'] >= covid_start]['Estimated Unemployment Rate (%)'].dropna()
        
        from scipy import stats
        t_stat, t_p_value = stats.ttest_ind(pre_covid, covid_period)
        
        st.write("**T-Test Results (Pre-COVID vs During COVID):**")
        st.write(f"- T-statistic: {t_stat:.4f}")
        st.write(f"- P-value: {t_p_value:.4f}")
        st.write(f"- Significant difference: {'Yes' if t_p_value < 0.05 else 'No'}")
        
        # ANOVA for regional differences
        regions = self.data['Region'].unique()
        region_groups = [self.data[self.data['Region'] == region]['Estimated Unemployment Rate (%)'].dropna() 
                        for region in regions]
        
        f_stat, f_p_value = stats.f_oneway(*region_groups)
        
        st.write("**ANOVA Results (Regional Differences):**")
        st.write(f"- F-statistic: {f_stat:.4f}")
        st.write(f"- P-value: {f_p_value:.4f}")
        st.write(f"- Significant differences: {'Yes' if f_p_value < 0.05 else 'No'}")
        
    def interactive_page(self):
        """Interactive charts page"""
        st.header("📊 Interactive Charts")
        
        # Interactive filters
        st.subheader("🔧 Interactive Filters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            selected_regions = st.multiselect(
                "Select Regions:",
                options=self.data['Region'].unique(),
                default=self.data['Region'].unique()[:3]
            )
            
        with col2:
            selected_area = st.selectbox(
                "Select Area:",
                options=['All', 'Rural', 'Urban']
            )
            
        with col3:
            date_range = st.date_input(
                "Select Date Range:",
                value=(self.data['Date'].min(), self.data['Date'].max()),
                min_value=self.data['Date'].min(),
                max_value=self.data['Date'].max()
            )
        
        # Filter data
        filtered_data = self.data[self.data['Region'].isin(selected_regions)]
        if selected_area != 'All':
            filtered_data = filtered_data[filtered_data['Area'] == selected_area]
        
        if len(date_range) == 2:
            start_date, end_date = date_range
            filtered_data = filtered_data[
                (filtered_data['Date'] >= pd.to_datetime(start_date)) &
                (filtered_data['Date'] <= pd.to_datetime(end_date))
            ]
        
        if len(filtered_data) > 0:
            # Interactive time series
            st.subheader("📈 Interactive Time Series")
            
            fig1 = px.line(filtered_data, x='Date', y='Estimated Unemployment Rate (%)',
                          color='Region', title='Interactive Unemployment Rate Trend',
                          labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})
            
            st.plotly_chart(fig1, use_container_width=True)
            
            # Interactive scatter plot
            st.subheader("🔍 Interactive Scatter Plot")
            
            fig2 = px.scatter(filtered_data, x='Estimated Employed', 
                            y='Estimated Unemployment Rate (%)',
                            color='Region', size='Estimated Labour Participation Rate (%)',
                            hover_data=['Date', 'Area'],
                            title='Employment vs Unemployment Rate',
                            labels={'Estimated Employed': 'Estimated Employed',
                                   'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)',
                                   'Estimated Labour Participation Rate (%)': 'Labour Participation Rate (%)'})
            
            st.plotly_chart(fig2, use_container_width=True)
            
            # Interactive 3D scatter plot
            st.subheader("🌐 3D Interactive Plot")
            
            fig3 = px.scatter_3d(filtered_data, 
                                x='Estimated Employed', 
                                y='Estimated Unemployment Rate (%)',
                                z='Estimated Labour Participation Rate (%)',
                                color='Region',
                                title='3D Visualization: Employment vs Unemployment vs Participation',
                                labels={'Estimated Employed': 'Estimated Employed',
                                       'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)',
                                       'Estimated Labour Participation Rate (%)': 'Labour Participation Rate (%)'})
            
            st.plotly_chart(fig3, use_container_width=True)
            
            # Summary statistics for filtered data
            st.subheader("📊 Filtered Data Summary")
            
            summary_stats = filtered_data.groupby('Region').agg({
                'Estimated Unemployment Rate (%)': ['mean', 'std', 'min', 'max'],
                'Estimated Employed': 'mean',
                'Estimated Labour Participation Rate (%)': 'mean'
            }).round(2)
            
            st.dataframe(summary_stats)
        else:
            st.warning("No data available for the selected filters. Please adjust your selection.")

def main():
    """Main function to run the Streamlit app"""
    dashboard = UnemploymentDashboard()
    dashboard.main_dashboard()

if __name__ == "__main__":
    main() 