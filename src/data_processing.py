"""
Data processing pipeline for ad performance data
"""

import pandas as pd
import numpy as np
import yaml
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self, config_path='config/params.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.features = self.config['data']['features']
        
    def load_raw_data(self, filepath=None) -> pd.DataFrame:
        """
        Load raw data from CSV
        """
        if filepath is None:
            filepath = self.config['data']['raw_path']
        
        df = pd.read_csv(filepath)
        print(f"Loaded data with shape: {df.shape}")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess the data
        """
        df_clean = df.copy()
        
        # 1. Handle missing values
        # For numerical columns, fill with median
        for col in self.features['numerical']:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # For categorical columns, fill with mode
        for col in self.features['categorical']:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        
        # 2. Remove unrealistic values
        cleaning_params = self.config['data']['cleaning']
        
        # Remove rows with too few impressions
        df_clean = df_clean[df_clean['impressions'] >= cleaning_params['min_impressions']]
        
        # Cap unrealistic CPC values
        df_clean['CPC'] = df_clean['CPC'].clip(upper=cleaning_params['max_cpc'])
        
        # Ensure CTR is within reasonable bounds
        df_clean['CTR'] = df_clean['CTR'].clip(
            lower=cleaning_params['min_ctr'],
            upper=cleaning_params['max_ctr']
        )
        
        # 3. Calculate ROAS if not present or fix if unrealistic
        if 'revenue' in df_clean.columns and 'ad_spend' in df_clean.columns:
            # Remove rows where ad_spend is 0 to avoid infinite ROAS
            df_clean = df_clean[df_clean['ad_spend'] > 0]
            df_clean['ROAS'] = df_clean['revenue'] / df_clean['ad_spend']
            
            # Cap extreme ROAS values (99th percentile)
            roas_99th = df_clean['ROAS'].quantile(0.99)
            df_clean['ROAS'] = df_clean['ROAS'].clip(upper=roas_99th)
        
        # 4. Feature engineering
        df_clean = self._create_features(df_clean)
        
        # 5. Sort by date
        if 'date' in df_clean.columns:
            df_clean['date'] = pd.to_datetime(df_clean['date'])
            df_clean = df_clean.sort_values('date')
        
        print(f"Cleaned data shape: {df_clean.shape}")
        return df_clean
    
    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for modeling
        """
        df_feat = df.copy()
        
        # 1. Temporal features
        if 'date' in df_feat.columns:
            df_feat['date'] = pd.to_datetime(df_feat['date'])
            df_feat['year'] = df_feat['date'].dt.year
            df_feat['month'] = df_feat['date'].dt.month
            df_feat['day_of_week'] = df_feat['date'].dt.dayofweek
            df_feat['is_weekend'] = df_feat['day_of_week'].isin([5, 6]).astype(int)
            df_feat['quarter'] = df_feat['date'].dt.quarter
        
        # 2. Interaction features
        df_feat['platform_industry'] = df_feat['platform'] + '_' + df_feat['industry']
        df_feat['campaign_platform'] = df_feat['campaign_type'] + '_' + df_feat['platform']
        
        # 3. Performance ratio features
        df_feat['spend_per_impression'] = np.where(
            df_feat['impressions'] > 0,
            df_feat['ad_spend'] / df_feat['impressions'],
            0
        )
        
        df_feat['conversion_rate'] = np.where(
            df_feat['clicks'] > 0,
            df_feat['conversions'] / df_feat['clicks'],
            0
        )
        
        df_feat['revenue_per_conversion'] = np.where(
            df_feat['conversions'] > 0,
            df_feat['revenue'] / df_feat['conversions'],
            0
        )
        
        # 4. Efficiency metrics
        df_feat['engagement_efficiency'] = df_feat['clicks'] / df_feat['impressions']
        df_feat['conversion_efficiency'] = df_feat['conversions'] / df_feat['clicks']
        
        return df_feat
    
    def prepare_modeling_data(self, df: pd.DataFrame, target_col='ROAS') -> Tuple[pd.DataFrame, pd.Series, list]:
        """
        Prepare data for machine learning
        """
        df_model = df.copy()
        
        # Separate features and target
        X = df_model.drop(columns=[target_col, 'date'] if 'date' in df_model.columns else [target_col])
        y = df_model[target_col]
        
        # Identify categorical columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # One-hot encoding for categorical variables
        X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        print(f"Modeling data shape - X: {X_encoded.shape}, y: {y.shape}")
        print(f"Categorical columns used: {categorical_cols}")
        
        return X_encoded, y, categorical_cols
    
    def save_processed_data(self, df: pd.DataFrame, filepath=None):
        """
        Save processed data to CSV
        """
        if filepath is None:
            filepath = self.config['data']['processed_path']
        
        df.to_csv(filepath, index=False)
        print(f"Processed data saved to: {filepath}")
        
    def run_pipeline(self, input_path=None, output_path=None) -> pd.DataFrame:
        """
        Run complete data processing pipeline
        """
        # Load data
        df_raw = self.load_raw_data(input_path)
        
        # Clean data
        df_clean = self.clean_data(df_raw)
        
        # Save processed data
        self.save_processed_data(df_clean, output_path)
        
        return df_clean