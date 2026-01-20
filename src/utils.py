"""
Utility functions for the Ad Performance Optimizer project
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath):
    """
    Load and validate the dataset
    """
    df = pd.read_csv(filepath)
    
    # Validate required columns
    required_columns = ['date', 'platform', 'campaign_type', 'industry', 'country',
                       'impressions', 'clicks', 'CTR', 'CPC', 'ad_spend',
                       'conversions', 'CPA', 'revenue', 'ROAS']
    
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Convert date column
    df['date'] = pd.to_datetime(df['date'])
    
    return df

def calculate_metrics(df):
    """
    Calculate additional marketing metrics
    """
    df_copy = df.copy()
    
    # Calculate derived metrics
    df_copy['conversion_rate'] = np.where(
        df_copy['clicks'] > 0,
        df_copy['conversions'] / df_copy['clicks'],
        0
    )
    
    df_copy['spend_per_impression'] = np.where(
        df_copy['impressions'] > 0,
        df_copy['ad_spend'] / df_copy['impressions'],
        0
    )
    
    df_copy['revenue_per_conversion'] = np.where(
        df_copy['conversions'] > 0,
        df_copy['revenue'] / df_copy['conversions'],
        0
    )
    
    # Calculate efficiency score (weighted metric)
    df_copy['efficiency_score'] = (
        0.4 * (df_copy['ROAS'] / df_copy['ROAS'].max()) +
        0.3 * (1 - df_copy['CPA'] / df_copy['CPA'].max()) +
        0.3 * (df_copy['CTR'] / df_copy['CTR'].max())
    )
    
    return df_copy

def create_performance_matrix(df, group_cols=['platform', 'industry']):
    """
    Create a performance matrix for analysis
    """
    performance = df.groupby(group_cols).agg({
        'ad_spend': 'sum',
        'revenue': 'sum',
        'conversions': 'sum',
        'impressions': 'sum',
        'clicks': 'sum'
    }).reset_index()
    
    # Calculate aggregated metrics
    performance['ROAS'] = performance['revenue'] / performance['ad_spend']
    performance['CPA'] = np.where(
        performance['conversions'] > 0,
        performance['ad_spend'] / performance['conversions'],
        0
    )
    performance['CTR'] = performance['clicks'] / performance['impressions']
    performance['conversion_rate'] = performance['conversions'] / performance['clicks']
    
    return performance

def plot_platform_comparison(df):
    """
    Create platform comparison visualization
    """
    platform_metrics = df.groupby('platform').agg({
        'ROAS': 'mean',
        'CPA': 'mean',
        'CTR': 'mean',
        'ad_spend': 'sum',
        'revenue': 'sum'
    }).reset_index()
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Average ROAS by Platform', 'Average CPA by Platform',
                       'Total Ad Spend', 'Total Revenue'),
        specs=[[{'type': 'bar'}, {'type': 'bar'}],
               [{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    # ROAS
    fig.add_trace(
        go.Bar(x=platform_metrics['platform'], y=platform_metrics['ROAS'],
               name='ROAS', marker_color='lightblue'),
        row=1, col=1
    )
    
    # CPA
    fig.add_trace(
        go.Bar(x=platform_metrics['platform'], y=platform_metrics['CPA'],
               name='CPA', marker_color='lightcoral'),
        row=1, col=2
    )
    
    # Ad Spend
    fig.add_trace(
        go.Bar(x=platform_metrics['platform'], y=platform_metrics['ad_spend'],
               name='Ad Spend', marker_color='lightgreen'),
        row=2, col=1
    )
    
    # Revenue
    fig.add_trace(
        go.Bar(x=platform_metrics['platform'], y=platform_metrics['revenue'],
               name='Revenue', marker_color='lightsalmon'),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False)
    return fig

def plot_trend_analysis(df, metric='ROAS'):
    """
    Plot time series trend for a specific metric
    """
    daily_metrics = df.groupby(['date', 'platform'])[metric].mean().reset_index()
    
    fig = px.line(daily_metrics, x='date', y=metric, color='platform',
                  title=f'{metric} Trend Over Time',
                  labels={metric: metric, 'date': 'Date'})
    
    fig.update_layout(hovermode='x unified')
    return fig

def highlight_performance(row, roas_threshold=2.0, cpa_threshold=50):
    """
    Highlight rows based on performance thresholds
    """
    styles = []
    if row['ROAS'] > roas_threshold:
        styles.append('background-color: lightgreen')
    elif row['ROAS'] < 1:
        styles.append('background-color: lightcoral')
    else:
        styles.append('')
    
    if row['CPA'] > cpa_threshold:
        styles.append('background-color: #ffcccc')
    else:
        styles.append('')
    
    return styles