# Unemployment Analysis Project

## 📊 Comprehensive Analysis of Unemployment Data in India (2019-2020)

This project provides a comprehensive analysis of unemployment data in India, with a particular focus on the impact of COVID-19. The analysis includes data preprocessing, exploratory data analysis, statistical analysis, machine learning models, and interactive visualizations.

## 🎯 Project Overview

Unemployment is measured by the unemployment rate, which is the number of people who are unemployed as a percentage of the total labor force. This project analyzes the sharp increase in unemployment rates during the COVID-19 pandemic and provides insights into regional patterns, temporal trends, and predictive modeling.

## 📁 Project Structure

```
Task2-unemployment/
├── Unemployment in India.csv              # Primary dataset
├── Unemployment_Rate_upto_11_2020.csv     # Extended dataset with coordinates
├── requirements.txt                       # Python dependencies
├── unemployment_analysis.py               # Main analysis script
├── machine_learning_analysis.py           # ML models and predictions
├── statistical_analysis.py                # Statistical testing and analysis
├── streamlit_app.py                       # Interactive web dashboard
├── README.md                              # Project documentation
└── generated_files/                       # Output files and visualizations
```

## 🚀 Features

### 📈 Core Analysis
- **Data Preprocessing**: Cleaning, merging, and feature engineering
- **Exploratory Data Analysis**: Comprehensive statistical summaries and visualizations
- **COVID-19 Impact Analysis**: Before vs during pandemic comparison
- **Regional Analysis**: State-wise unemployment patterns
- **Temporal Analysis**: Time series trends and seasonal patterns

### 🤖 Machine Learning
- **Predictive Modeling**: Multiple ML algorithms for unemployment prediction
- **Feature Importance**: Analysis of key predictors
- **Time Series Forecasting**: Future unemployment rate predictions
- **Clustering Analysis**: Regional grouping based on unemployment patterns

### 📊 Statistical Analysis
- **Hypothesis Testing**: T-tests, ANOVA, correlation analysis
- **Normality Tests**: Distribution analysis and statistical tests
- **Regression Diagnostics**: Model validation and assumptions testing
- **Time Series Decomposition**: Trend, seasonal, and residual components

### 🌐 Interactive Dashboard
- **Streamlit Web App**: User-friendly interface for data exploration
- **Interactive Visualizations**: Plotly charts with filtering capabilities
- **Real-time Analysis**: Dynamic charts and statistical summaries
- **Geographic Visualization**: Map-based regional analysis

## 📋 Requirements

### Python Dependencies
```
pandas==2.1.4
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.17.0
scikit-learn==1.3.2
scipy==1.11.4
statsmodels==0.14.0
folium==0.15.1
geopandas==0.14.1
streamlit==1.28.2
dash==2.16.1
dash-bootstrap-components==1.5.0
dash-core-components==2.0.0
dash-html-components==2.0.0
jupyter==1.0.0
ipywidgets==8.1.1
openpyxl==3.1.2
xlrd==2.0.1
requests==2.31.0
beautifulsoup4==4.12.2
wordcloud==1.9.2
textblob==0.17.1
nltk==3.8.1
```

## 🛠️ Installation and Setup

### 1. Clone the Repository
```bash
git clone <repository-url>
cd Task2-unemployment
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Analysis

#### Option A: Complete Analysis Script
```bash
python unemployment_analysis.py
```

#### Option B: Interactive Dashboard
```bash
streamlit run streamlit_app.py
```

#### Option C: Individual Modules
```bash
# Machine Learning Analysis
python machine_learning_analysis.py

# Statistical Analysis
python statistical_analysis.py
```

## 📊 Dataset Description

### Primary Dataset: `Unemployment in India.csv`
- **Region**: State/Union Territory name
- **Date**: Observation date (DD-MM-YYYY format)
- **Frequency**: Data collection frequency (Monthly)
- **Estimated Unemployment Rate (%)**: Unemployment percentage
- **Estimated Employed**: Number of employed people
- **Estimated Labour Participation Rate (%)**: Labor force participation rate
- **Area**: Rural/Urban classification

### Extended Dataset: `Unemployment_Rate_upto_11_2020.csv`
- Additional columns include:
- **Region**: Geographic region (North, South, East, West, Northeast)
- **longitude, latitude**: Geographic coordinates for mapping

## 🔍 Key Findings

### COVID-19 Impact
- **Significant Increase**: Unemployment rates increased dramatically during COVID-19
- **Regional Variations**: Different states experienced varying levels of impact
- **Recovery Patterns**: Gradual recovery observed in later months

### Regional Patterns
- **High Unemployment States**: Certain states consistently showed higher unemployment rates
- **Urban vs Rural**: Different patterns between urban and rural areas
- **Geographic Clustering**: Regional similarities in unemployment patterns

### Temporal Trends
- **Seasonal Patterns**: Observable seasonal variations in unemployment rates
- **Pre-COVID Stability**: Relatively stable unemployment rates before March 2020
- **Post-COVID Volatility**: Increased volatility in unemployment rates

## 📈 Machine Learning Results

### Model Performance
- **Best Model**: Random Forest achieved highest prediction accuracy
- **Key Features**: Temporal features (lags, rolling statistics) are most important
- **Prediction Accuracy**: Models can effectively predict unemployment rates

### Feature Importance
1. **Temporal Features**: Previous month unemployment rates
2. **Employment Data**: Current employment levels
3. **Labor Participation**: Labor force participation rates
4. **Regional Factors**: State and area characteristics
5. **COVID Indicator**: Pandemic period classification

## 📊 Generated Outputs

### Visualizations
- `unemployment_trend.png`: Time series trend analysis
- `regional_comparison.png`: Regional unemployment comparison
- `covid_impact_analysis.png`: COVID-19 impact visualization
- `correlation_matrix.png`: Variable correlation analysis
- `feature_importance.png`: ML feature importance
- `clustering_analysis.png`: Regional clustering results
- `time_series_forecast.png`: Future predictions

### Interactive Files
- `unemployment_map.html`: Geographic distribution map
- `interactive_unemployment_trend.html`: Interactive time series
- `interactive_regional_comparison.html`: Interactive regional analysis
- `interactive_scatter_plot.html`: Interactive scatter plots

### Reports
- `unemployment_analysis_report.txt`: Comprehensive analysis report
- `machine_learning_report.txt`: ML model performance and insights
- `statistical_analysis_report.txt`: Statistical test results

## 🌐 Interactive Dashboard Features

### Navigation Pages
1. **🏠 Overview**: Key metrics and data summary
2. **📈 Trends Analysis**: Time series and seasonal analysis
3. **🗺️ Regional Analysis**: Geographic and regional comparisons
4. **🦠 COVID-19 Impact**: Pandemic-specific analysis
5. **🔍 Statistical Analysis**: Statistical tests and correlations
6. **📊 Interactive Charts**: Dynamic visualizations

### Interactive Features
- **Filtering**: Select regions, areas, and date ranges
- **Dynamic Charts**: Real-time chart updates based on selections
- **Statistical Tests**: Interactive hypothesis testing
- **3D Visualizations**: Multi-dimensional data exploration

## 🔬 Statistical Analysis

### Hypothesis Tests
- **T-Test**: Pre vs during COVID unemployment rates
- **ANOVA**: Regional unemployment differences
- **Correlation Analysis**: Variable relationships
- **Normality Tests**: Distribution analysis

### Time Series Analysis
- **Stationarity Tests**: ADF and KPSS tests
- **Decomposition**: Trend, seasonal, and residual components
- **Autocorrelation**: ACF and PACF analysis

## 🤖 Machine Learning Models

### Algorithms Used
1. **Linear Regression**: Baseline model
2. **Ridge Regression**: Regularized linear model
3. **Lasso Regression**: Feature selection model
4. **Random Forest**: Ensemble tree model
5. **Gradient Boosting**: Advanced ensemble model
6. **Support Vector Regression**: Non-linear model

### Model Evaluation
- **Cross-Validation**: Robust performance assessment
- **Multiple Metrics**: MSE, MAE, R² evaluation
- **Feature Importance**: Model interpretability
- **Time Series Forecasting**: Future predictions

## 📝 Usage Examples

### Basic Analysis
```python
from unemployment_analysis import UnemploymentAnalyzer

# Initialize analyzer
analyzer = UnemploymentAnalyzer()

# Run complete analysis
analyzer.basic_statistics()
analyzer.covid_impact_analysis()
analyzer.create_visualizations()
```

### Machine Learning
```python
from machine_learning_analysis import run_ml_analysis

# Run ML analysis
ml_analyzer, results, feature_importance = run_ml_analysis(data)
```

### Statistical Analysis
```python
from statistical_analysis import run_statistical_analysis

# Run statistical analysis
stat_analyzer = run_statistical_analysis(data)
```

## 🎯 Key Insights

### Economic Impact
- COVID-19 caused unprecedented unemployment spikes
- Recovery patterns varied significantly across regions
- Labor force participation rates declined during the pandemic

### Policy Implications
- Need for region-specific employment policies
- Importance of monitoring seasonal unemployment patterns
- Value of early warning systems for economic shocks

### Data Science Applications
- Machine learning can effectively predict unemployment trends
- Temporal features are crucial for accurate predictions
- Geographic clustering reveals regional economic patterns

## 🔮 Future Enhancements

### Potential Improvements
1. **Additional Data Sources**: Include more economic indicators
2. **Advanced ML Models**: Deep learning and neural networks
3. **Real-time Updates**: Live data integration
4. **Predictive Analytics**: More sophisticated forecasting models
5. **Policy Impact Analysis**: Evaluate policy effectiveness

### Technical Enhancements
1. **API Integration**: Real-time data feeds
2. **Cloud Deployment**: Scalable web application
3. **Mobile App**: Cross-platform accessibility
4. **Advanced Visualizations**: 3D and VR capabilities
5. **Automated Reporting**: Scheduled report generation

## 📞 Contact and Support

For questions, suggestions, or collaboration opportunities, please contact the project maintainers.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Data sources: Government of India employment statistics
- Libraries: Open-source Python data science ecosystem
- Community: Data science and economics research community

---

**Note**: This project contains over 1000 lines of code and provides a comprehensive analysis framework for unemployment data. The modular design allows for easy extension and customization based on specific requirements. 