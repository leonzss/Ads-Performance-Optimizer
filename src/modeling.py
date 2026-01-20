"""
Machine learning models for ad performance prediction
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import pickle
import yaml
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class ROASPredictor:
    def __init__(self, config_path='config/params.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def train_model(self, X: pd.DataFrame, y: pd.Series, model_type='xgboost') -> Dict[str, Any]:
        """
        Train ROAS prediction model
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config['modeling']['roas_prediction']['test_size'],
            random_state=self.config['modeling']['roas_prediction']['random_state']
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Initialize model
        if model_type == 'xgboost':
            params = self.config['modeling']['roas_prediction']['hyperparams']['xgboost']
            self.model = xgb.XGBRegressor(**params, random_state=42)
        elif model_type == 'random_forest':
            params = self.config['modeling']['roas_prediction']['hyperparams']['random_forest']
            self.model = RandomForestRegressor(**params, random_state=42)
        elif model_type == 'linear':
            self.model = LinearRegression()
        else:
            self.model = GradientBoostingRegressor(random_state=42)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred)
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            feature_importance = None
        
        return {
            'model': self.model,
            'metrics': metrics,
            'feature_importance': feature_importance,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics
        """
        metrics = {
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_model() first.")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def save_model(self, filepath='models/roas_predictor.pkl'):
        """
        Save trained model to disk
        """
        if self.model is None:
            raise ValueError("No model to save. Train model first.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath='models/roas_predictor.pkl'):
        """
        Load trained model from disk
        """
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from: {filepath}")

class BudgetOptimizer:
    def __init__(self, config_path='config/params.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
    def optimize_allocation(self, historical_data: pd.DataFrame) -> Dict[str, float]:
        """
        Optimize budget allocation across platforms using historical performance
        """
        # Calculate average ROAS per platform
        platform_performance = historical_data.groupby('platform').agg({
            'ROAS': 'mean',
            'CPA': 'mean',
            'conversions': 'sum',
            'ad_spend': 'sum'
        }).reset_index()
        
        # Calculate conversion rate per dollar
        platform_performance['conversions_per_dollar'] = (
            platform_performance['conversions'] / platform_performance['ad_spend']
        )
        
        # Normalize scores for allocation
        platform_performance['score'] = (
            0.6 * platform_performance['ROAS'] / platform_performance['ROAS'].max() +
            0.4 * platform_performance['conversions_per_dollar'] / platform_performance['conversions_per_dollar'].max()
        )
        
        # Allocate budget based on scores
        total_score = platform_performance['score'].sum()
        total_budget = self.config['optimization']['total_budget']
        
        allocation = {}
        for _, row in platform_performance.iterrows():
            platform_budget = (row['score'] / total_score) * total_budget
            
            # Apply minimum budget constraint
            min_budget = self.config['optimization']['min_platform_budget']
            platform_budget = max(platform_budget, min_budget)
            
            allocation[row['platform']] = round(platform_budget, 2)
        
        # Adjust for total budget constraint
        total_allocated = sum(allocation.values())
        if total_allocated > total_budget:
            # Scale down proportionally
            scale_factor = total_budget / total_allocated
            allocation = {k: v * scale_factor for k, v in allocation.items()}
        
        return allocation
    
    def simulate_scenarios(self, historical_data: pd.DataFrame, 
                          scenarios: Dict[str, Dict[str, float]]) -> Dict[str, Dict]:
        """
        Simulate different budget allocation scenarios
        """
        results = {}
        
        # Calculate baseline (current allocation)
        current_allocation = historical_data.groupby('platform')['ad_spend'].sum().to_dict()
        current_revenue = historical_data['revenue'].sum()
        current_roas = current_revenue / sum(current_allocation.values())
        
        results['baseline'] = {
            'allocation': current_allocation,
            'predicted_revenue': current_revenue,
            'predicted_roas': current_roas
        }
        
        # Calculate platform efficiency (revenue per dollar)
        platform_efficiency = historical_data.groupby('platform').apply(
            lambda x: x['revenue'].sum() / x['ad_spend'].sum()
        ).to_dict()
        
        # Simulate each scenario
        for scenario_name, allocation in scenarios.items():
            predicted_revenue = 0
            
            for platform, budget in allocation.items():
                if platform in platform_efficiency:
                    predicted_revenue += budget * platform_efficiency[platform]
                else:
                    # Use average efficiency for unknown platforms
                    avg_efficiency = np.mean(list(platform_efficiency.values()))
                    predicted_revenue += budget * avg_efficiency
            
            total_budget = sum(allocation.values())
            predicted_roas = predicted_revenue / total_budget if total_budget > 0 else 0
            
            results[scenario_name] = {
                'allocation': allocation,
                'predicted_revenue': round(predicted_revenue, 2),
                'predicted_roas': round(predicted_roas, 2)
            }
        
        return results