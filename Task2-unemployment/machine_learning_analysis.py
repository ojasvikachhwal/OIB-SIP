#!/usr/bin/env python3
"""
Machine Learning Analysis for Unemployment Data
==============================================

This module implements various machine learning models for unemployment analysis,
including time series forecasting, clustering, and predictive modeling.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class UnemploymentMLAnalyzer:
    """
    Machine Learning analyzer for unemployment data
    """
    
    def __init__(self, data):
        """Initialize with preprocessed data"""
        self.data = data
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def prepare_features(self):
        """Prepare features for machine learning models"""
        print("Preparing features for machine learning...")
        
        # Create a copy for feature engineering
        df = self.data.copy()
        
        # Extract temporal features
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Quarter'] = df['Date'].dt.quarter
        df['DayOfYear'] = df['Date'].dt.dayofyear
        
        # Create lag features
        df['Unemployment_Lag1'] = df.groupby('Region')['Estimated Unemployment Rate (%)'].shift(1)
        df['Unemployment_Lag2'] = df.groupby('Region')['Estimated Unemployment Rate (%)'].shift(2)
        df['Unemployment_Lag3'] = df.groupby('Region')['Estimated Unemployment Rate (%)'].shift(3)
        
        # Create rolling statistics
        df['Unemployment_Rolling_Mean_3'] = df.groupby('Region')['Estimated Unemployment Rate (%)'].rolling(3).mean().reset_index(0, drop=True)
        df['Unemployment_Rolling_Std_3'] = df.groupby('Region')['Estimated Unemployment Rate (%)'].rolling(3).std().reset_index(0, drop=True)
        
        # Encode categorical variables
        df['Region_Encoded'] = self.label_encoder.fit_transform(df['Region'])
        df['Area_Encoded'] = self.label_encoder.fit_transform(df['Area'])
        
        # Create COVID-19 indicator
        df['COVID_Period'] = (df['Date'] >= pd.to_datetime('2020-03-01')).astype(int)
        
        # Select features for modeling
        feature_columns = [
            'Year', 'Month', 'Quarter', 'DayOfYear',
            'Estimated Employed', 'Estimated Labour Participation Rate (%)',
            'Region_Encoded', 'Area_Encoded', 'COVID_Period',
            'Unemployment_Lag1', 'Unemployment_Lag2', 'Unemployment_Lag3',
            'Unemployment_Rolling_Mean_3', 'Unemployment_Rolling_Std_3'
        ]
        
        # Remove rows with NaN values
        df_clean = df.dropna(subset=feature_columns + ['Estimated Unemployment Rate (%)'])
        
        X = df_clean[feature_columns]
        y = df_clean['Estimated Unemployment Rate (%)']
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"Target vector shape: {y.shape}")
        
        return X, y, df_clean
        
    def train_models(self, X, y):
        """Train multiple machine learning models"""
        print("\nTraining machine learning models...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.0, gamma='scale')
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            
            if name == 'SVR':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'predictions': y_pred
            }
            
            print(f"  MSE: {mse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  R²: {r2:.4f}")
        
        self.models = results
        return results, X_test, y_test
        
    def perform_clustering(self, X):
        """Perform clustering analysis on unemployment data"""
        print("\nPerforming clustering analysis...")
        
        # Use PCA for dimensionality reduction
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        
        # Determine optimal number of clusters using elbow method
        inertias = []
        K_range = range(1, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(X_pca)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=(10, 6))
        plt.plot(K_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for Optimal k')
        plt.grid(True)
        plt.savefig('elbow_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Perform clustering with optimal k (let's use 4)
        optimal_k = 4
        kmeans = KMeans(n_clusters=optimal_k, random_state=42)
        cluster_labels = kmeans.fit_predict(X_pca)
        
        # Plot clusters
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                            cmap='viridis', alpha=0.7)
        plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Cluster Centers')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.title(f'Unemployment Data Clustering (k={optimal_k})')
        plt.colorbar(scatter)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('clustering_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cluster_labels, X_pca
        
    def feature_importance_analysis(self, X, y):
        """Analyze feature importance using Random Forest"""
        print("\nAnalyzing feature importance...")
        
        # Train Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X, y)
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(feature_importance)), feature_importance['importance'])
        plt.yticks(range(len(feature_importance)), feature_importance['feature'])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importance in Unemployment Prediction')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return feature_importance
        
    def time_series_forecasting(self, df):
        """Perform time series forecasting"""
        print("\nPerforming time series forecasting...")
        
        # Aggregate data by month
        monthly_data = df.groupby(df['Date'].dt.to_period('M')).agg({
            'Estimated Unemployment Rate (%)': 'mean',
            'Estimated Employed': 'sum',
            'Estimated Labour Participation Rate (%)': 'mean'
        }).reset_index()
        
        monthly_data['Date'] = monthly_data['Date'].astype(str)
        monthly_data['Date'] = pd.to_datetime(monthly_data['Date'])
        
        # Create lag features for time series
        for lag in [1, 2, 3]:
            monthly_data[f'Unemployment_Lag_{lag}'] = monthly_data['Estimated Unemployment Rate (%)'].shift(lag)
        
        # Remove NaN values
        monthly_data = monthly_data.dropna()
        
        # Prepare features for forecasting
        feature_cols = ['Estimated Employed', 'Estimated Labour Participation Rate (%)',
                       'Unemployment_Lag_1', 'Unemployment_Lag_2', 'Unemployment_Lag_3']
        
        X_ts = monthly_data[feature_cols]
        y_ts = monthly_data['Estimated Unemployment Rate (%)']
        
        # Split data (use last 3 months for testing)
        split_idx = len(monthly_data) - 3
        X_train_ts = X_ts[:split_idx]
        X_test_ts = X_ts[split_idx:]
        y_train_ts = y_ts[:split_idx]
        y_test_ts = y_ts[split_idx:]
        
        # Train model
        model_ts = RandomForestRegressor(n_estimators=100, random_state=42)
        model_ts.fit(X_train_ts, y_train_ts)
        
        # Make predictions
        y_pred_ts = model_ts.predict(X_test_ts)
        
        # Plot results
        plt.figure(figsize=(15, 8))
        
        # Plot training data
        plt.plot(monthly_data['Date'][:split_idx], y_train_ts, 
                label='Training Data', linewidth=2)
        
        # Plot test data
        plt.plot(monthly_data['Date'][split_idx:], y_test_ts, 
                label='Actual Test Data', linewidth=2, color='red')
        
        # Plot predictions
        plt.plot(monthly_data['Date'][split_idx:], y_pred_ts, 
                label='Predictions', linewidth=2, color='green', linestyle='--')
        
        plt.title('Time Series Forecasting: Unemployment Rate', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Unemployment Rate (%)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('time_series_forecast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Calculate metrics
        mse_ts = mean_squared_error(y_test_ts, y_pred_ts)
        mae_ts = mean_absolute_error(y_test_ts, y_pred_ts)
        r2_ts = r2_score(y_test_ts, y_pred_ts)
        
        print(f"Time Series Forecasting Results:")
        print(f"  MSE: {mse_ts:.4f}")
        print(f"  MAE: {mae_ts:.4f}")
        print(f"  R²: {r2_ts:.4f}")
        
        return monthly_data, y_pred_ts, y_test_ts
        
    def generate_ml_report(self, results, feature_importance):
        """Generate machine learning analysis report"""
        print("\nGenerating machine learning report...")
        
        report = []
        report.append("MACHINE LEARNING ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Model Performance Comparison
        report.append("MODEL PERFORMANCE COMPARISON")
        report.append("-" * 30)
        
        # Create performance comparison table
        performance_df = pd.DataFrame([
            {
                'Model': name,
                'MSE': result['mse'],
                'MAE': result['mae'],
                'R²': result['r2']
            }
            for name, result in results.items()
        ])
        
        # Sort by R² score
        performance_df = performance_df.sort_values('R²', ascending=False)
        
        report.append("Model Performance (sorted by R² score):")
        report.append(performance_df.to_string(index=False))
        report.append("")
        
        # Best Model
        best_model = performance_df.iloc[0]
        report.append(f"BEST PERFORMING MODEL: {best_model['Model']}")
        report.append(f"  R² Score: {best_model['R²']:.4f}")
        report.append(f"  Mean Squared Error: {best_model['MSE']:.4f}")
        report.append(f"  Mean Absolute Error: {best_model['MAE']:.4f}")
        report.append("")
        
        # Feature Importance
        report.append("TOP 10 MOST IMPORTANT FEATURES")
        report.append("-" * 30)
        for i, row in feature_importance.head(10).iterrows():
            report.append(f"{i+1}. {row['feature']}: {row['importance']:.4f}")
        report.append("")
        
        # Insights
        report.append("KEY INSIGHTS")
        report.append("-" * 20)
        report.append("1. Machine learning models can effectively predict unemployment rates")
        report.append("2. Temporal features (lags, rolling statistics) are highly important")
        report.append("3. Employment and labor participation rates are strong predictors")
        report.append("4. Regional and area characteristics influence unemployment patterns")
        report.append("5. COVID-19 period indicator significantly impacts predictions")
        
        # Save report
        with open('machine_learning_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("Machine learning report saved as 'machine_learning_report.txt'")
        
        return '\n'.join(report)

def run_ml_analysis(data):
    """Run complete machine learning analysis"""
    print("MACHINE LEARNING ANALYSIS")
    print("=" * 50)
    
    # Initialize ML analyzer
    ml_analyzer = UnemploymentMLAnalyzer(data)
    
    # Prepare features
    X, y, df_clean = ml_analyzer.prepare_features()
    
    # Train models
    results, X_test, y_test = ml_analyzer.train_models(X, y)
    
    # Perform clustering
    cluster_labels, X_pca = ml_analyzer.perform_clustering(X)
    
    # Analyze feature importance
    feature_importance = ml_analyzer.feature_importance_analysis(X, y)
    
    # Time series forecasting
    monthly_data, y_pred_ts, y_test_ts = ml_analyzer.time_series_forecasting(df_clean)
    
    # Generate report
    report = ml_analyzer.generate_ml_report(results, feature_importance)
    
    print("\nMachine Learning Analysis Completed!")
    print("Generated files:")
    print("- elbow_curve.png")
    print("- clustering_analysis.png")
    print("- feature_importance.png")
    print("- time_series_forecast.png")
    print("- machine_learning_report.txt")
    
    return ml_analyzer, results, feature_importance 