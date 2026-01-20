"""
Streamlit dashboard for Ad Performance Optimizer
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing import DataProcessor
from src.modeling import ROASPredictor, BudgetOptimizer
from src.utils import load_data, calculate_metrics, plot_platform_comparison, plot_trend_analysis

# Page configuration
st.set_page_config(
    page_title="Ad Performance Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
@st.cache_resource
def load_config():
    with open('config/params.yaml', 'r') as f:
        return yaml.safe_load(f)

config = load_config()

# Cache data loading - FIXED VERSION
@st.cache_data
def load_and_process_data():
    processor = DataProcessor()
    try:
        # Try to load processed data first
        df = pd.read_csv(config['data']['processed_path'])
    except:
        # If not available, process from raw
        df = processor.run_pipeline()
    
    df = calculate_metrics(df)
    
    # FIX: Convert date to datetime if it's string
    if isinstance(df['date'].iloc[0] if len(df) > 0 else None, str):
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Remove rows with invalid dates
    df = df.dropna(subset=['date'])
    
    return df

class AdPerformanceDashboard:
    def __init__(self):
        self.df = load_and_process_data()
        self.processor = DataProcessor()
        self.roas_predictor = ROASPredictor()
        self.budget_optimizer = BudgetOptimizer()
        
        # Try to load trained model
        try:
            self.roas_predictor.load_model('models/roas_predictor.pkl')
            self.model_loaded = True
        except:
            self.model_loaded = False
    
    def run(self):
        # Sidebar
        with st.sidebar:
            st.title("📊 Navigation")
            
            page = st.radio(
                "Select Page",
                ["📈 Overview", "🔍 Platform Analysis", "🤖 ROAS Predictor", 
                 "💰 Budget Optimizer", "📋 Campaign Diagnostics"]
            )
            
            st.markdown("---")
            
            # Filters
            st.subheader("🔍 Filters")
            
            # FIX: Handle date conversion safely
            try:
                # Ensure date is datetime
                if not pd.api.types.is_datetime64_any_dtype(self.df['date']):
                    self.df['date'] = pd.to_datetime(self.df['date'], errors='coerce')
                
                min_date = self.df['date'].min()
                max_date = self.df['date'].max()
                
                # Handle potential NaT values
                if pd.isna(min_date):
                    min_date = pd.Timestamp('2023-01-01')
                if pd.isna(max_date):
                    max_date = pd.Timestamp('2023-12-31')
                
                min_date = min_date.date()
                max_date = max_date.date()
                
            except Exception as e:
                st.warning(f"Date conversion issue: {e}")
                min_date = datetime(2023, 1, 1).date()
                max_date = datetime(2023, 12, 31).date()
            
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
            
            # Platform filter
            platforms = st.multiselect(
                "Platforms",
                options=self.df['platform'].unique(),
                default=self.df['platform'].unique()
            )
            
            # Industry filter
            industries = st.multiselect(
                "Industries",
                options=self.df['industry'].unique(),
                default=self.df['industry'].unique()
            )
            
            # Country filter
            countries = st.multiselect(
                "Countries",
                options=self.df['country'].unique(),
                default=self.df['country'].unique()[:5]  # Default to first 5
            )
        
        # Apply filters
        filtered_df = self.df.copy()
        
        # FIX: Check if date_range is valid
        if len(date_range) == 2:
            try:
                # Ensure filtered_df date is datetime
                if not pd.api.types.is_datetime64_any_dtype(filtered_df['date']):
                    filtered_df['date'] = pd.to_datetime(filtered_df['date'], errors='coerce')
                
                filtered_df = filtered_df[
                    (filtered_df['date'].dt.date >= date_range[0]) &
                    (filtered_df['date'].dt.date <= date_range[1])
                ]
            except Exception as e:
                st.warning(f"Date filtering issue: {e}")
        
        if platforms:
            filtered_df = filtered_df[filtered_df['platform'].isin(platforms)]
        
        if industries:
            filtered_df = filtered_df[filtered_df['industry'].isin(industries)]
        
        if countries:
            filtered_df = filtered_df[filtered_df['country'].isin(countries)]
        
        # Page routing
        if page == "📈 Overview":
            self.show_overview(filtered_df)
        elif page == "🔍 Platform Analysis":
            self.show_platform_analysis(filtered_df)
        elif page == "🤖 ROAS Predictor":
            self.show_roas_predictor(filtered_df)
        elif page == "💰 Budget Optimizer":
            self.show_budget_optimizer(filtered_df)
        elif page == "📋 Campaign Diagnostics":
            self.show_campaign_diagnostics(filtered_df)
    
    def show_overview(self, df):
        st.title("📈 Marketing Performance Overview")
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_revenue = df['revenue'].sum()
            st.metric("Total Revenue", f"${total_revenue:,.0f}")
        
        with col2:
            total_spend = df['ad_spend'].sum()
            st.metric("Total Ad Spend", f"${total_spend:,.0f}")
        
        with col3:
            overall_roas = total_revenue / total_spend if total_spend > 0 else 0
            st.metric("Overall ROAS", f"{overall_roas:.2f}")
        
        with col4:
            total_conversions = df['conversions'].sum()
            st.metric("Total Conversions", f"{total_conversions:,.0f}")
        
        st.markdown("---")
        
        # Charts Row 1
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Revenue Trend")
            try:
                fig = plot_trend_analysis(df, metric='revenue')
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating trend chart: {e}")
        
        with col2:
            st.subheader("Platform Performance Comparison")
            try:
                fig = plot_platform_comparison(df)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating platform comparison: {e}")
        
        # Charts Row 2
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("ROAS by Industry")
            try:
                industry_roas = df.groupby('industry')['ROAS'].mean().sort_values(ascending=False)
                fig = px.bar(industry_roas, title="Average ROAS by Industry")
                fig.update_layout(xaxis_title="Industry", yaxis_title="Average ROAS")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating industry chart: {e}")
        
        with col2:
            st.subheader("Top Performing Countries")
            try:
                country_perf = df.groupby('country').agg({
                    'ROAS': 'mean',
                    'revenue': 'sum'
                }).nlargest(10, 'revenue').reset_index()
                
                fig = px.scatter(country_perf, x='revenue', y='ROAS', text='country',
                               size='revenue', color='ROAS',
                               title="Revenue vs ROAS by Country")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating country chart: {e}")
    
    def show_platform_analysis(self, df):
        st.title("🔍 Platform Deep Dive Analysis")
        
        if df.empty:
            st.warning("No data available for the selected filters")
            return
        
        # Platform selector
        selected_platform = st.selectbox(
            "Select Platform for Analysis",
            options=df['platform'].unique()
        )
        
        platform_df = df[df['platform'] == selected_platform]
        
        if platform_df.empty:
            st.warning(f"No data available for {selected_platform}")
            return
        
        # Platform-specific KPIs
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            platform_spend = platform_df['ad_spend'].sum()
            st.metric(f"{selected_platform} Spend", f"${platform_spend:,.0f}")
        
        with col2:
            platform_revenue = platform_df['revenue'].sum()
            st.metric(f"{selected_platform} Revenue", f"${platform_revenue:,.0f}")
        
        with col3:
            platform_roas = platform_revenue / platform_spend if platform_spend > 0 else 0
            st.metric(f"{selected_platform} ROAS", f"{platform_roas:.2f}")
        
        with col4:
            platform_ctr = platform_df['CTR'].mean()
            st.metric(f"{selected_platform} Avg CTR", f"{platform_ctr:.2%}")
        
        st.markdown("---")
        
        # Platform performance by industry
        st.subheader(f"{selected_platform} Performance by Industry")
        
        industry_analysis = platform_df.groupby('industry').agg({
            'ROAS': 'mean',
            'CPA': 'mean',
            'ad_spend': 'sum',
            'conversions': 'sum'
        }).reset_index()
        
        # Create two columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                fig = px.bar(industry_analysis.nlargest(10, 'ROAS'), 
                            x='industry', y='ROAS',
                            title=f"Top 10 Industries by ROAS on {selected_platform}")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating industry ROAS chart: {e}")
        
        with col2:
            try:
                fig = px.scatter(industry_analysis, x='ad_spend', y='conversions',
                               size='ROAS', color='industry',
                               title=f"Spend vs Conversions by Industry on {selected_platform}")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating scatter chart: {e}")
        
        # Campaign type analysis
        st.subheader(f"Campaign Type Performance on {selected_platform}")
        
        try:
            campaign_analysis = platform_df.groupby('campaign_type').agg({
                'ROAS': 'mean',
                'CTR': 'mean',
                'conversion_rate': 'mean'
            }).reset_index()
            
            fig = go.Figure(data=[
                go.Bar(name='ROAS', x=campaign_analysis['campaign_type'], 
                      y=campaign_analysis['ROAS'], yaxis='y'),
                go.Scatter(name='CTR', x=campaign_analysis['campaign_type'],
                          y=campaign_analysis['CTR'], yaxis='y2', mode='lines+markers')
            ])
            
            fig.update_layout(
                title="Campaign Type Performance",
                yaxis=dict(title="ROAS"),
                yaxis2=dict(title="CTR", overlaying='y', side='right'),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating campaign analysis: {e}")
    
    def show_roas_predictor(self, df):
        st.title("🤖 ROAS Prediction Engine")
        
        if not self.model_loaded:
            st.warning("No trained model found. Please train a model first.")
            
            if st.button("Train ROAS Prediction Model"):
                with st.spinner("Training model..."):
                    try:
                        # Prepare data
                        X, y, _ = self.processor.prepare_modeling_data(df)
                        
                        # Train model
                        result = self.roas_predictor.train_model(X, y, model_type='xgboost')
                        
                        # Save model
                        self.roas_predictor.save_model()
                        
                        # Show results
                        st.success("Model trained successfully!")
                        
                        # Display metrics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("R² Score", f"{result['metrics']['R2']:.3f}")
                        with col2:
                            st.metric("MAE", f"{result['metrics']['MAE']:.3f}")
                        with col3:
                            st.metric("MAPE", f"{result['metrics']['MAPE']:.1f}%")
                        
                        # Feature importance
                        if result['feature_importance'] is not None:
                            st.subheader("Top 10 Important Features")
                            fig = px.bar(result['feature_importance'].head(10), 
                                        x='importance', y='feature',
                                        orientation='h')
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Reload model
                        self.roas_predictor.load_model('models/roas_predictor.pkl')
                        self.model_loaded = True
                        
                    except Exception as e:
                        st.error(f"Error training model: {e}")
            
            return
        
        st.success("Model loaded successfully!")
        
        # Prediction interface
        st.subheader("Predict ROAS for New Campaign")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            platform = st.selectbox("Platform", options=df['platform'].unique())
            campaign_type = st.selectbox("Campaign Type", options=df['campaign_type'].unique())
            industry = st.selectbox("Industry", options=df['industry'].unique())
        
        with col2:
            country = st.selectbox("Country", options=df['country'].unique())
            impressions = st.number_input("Impressions", min_value=1000, value=10000)
            clicks = st.number_input("Clicks", min_value=10, value=100)
        
        with col3:
            ad_spend = st.number_input("Ad Spend ($)", min_value=10, value=1000)
            cpc = st.number_input("CPC ($)", min_value=0.01, value=1.0)
            conversions = st.number_input("Conversions", min_value=0, value=10)
        
        if st.button("Predict ROAS"):
            try:
                # Create input DataFrame
                input_data = pd.DataFrame([{
                    'platform': platform,
                    'campaign_type': campaign_type,
                    'industry': industry,
                    'country': country,
                    'impressions': impressions,
                    'clicks': clicks,
                    'CTR': clicks / impressions if impressions > 0 else 0,
                    'CPC': cpc,
                    'ad_spend': ad_spend,
                    'conversions': conversions,
                    'CPA': ad_spend / conversions if conversions > 0 else 0,
                    'revenue': 0  # Placeholder, will be predicted
                }])
                
                # Prepare features (same as training)
                input_processed, _, _ = self.processor.prepare_modeling_data(input_data)
                
                # Align columns with training data
                missing_cols = set(self.roas_predictor.feature_names) - set(input_processed.columns)
                extra_cols = set(input_processed.columns) - set(self.roas_predictor.feature_names)
                
                # Add missing columns with 0
                for col in missing_cols:
                    input_processed[col] = 0
                
                # Remove extra columns
                input_processed = input_processed[self.roas_predictor.feature_names]
                
                # Make prediction
                predicted_roas = self.roas_predictor.predict(input_processed)[0]
                predicted_revenue = ad_spend * predicted_roas
                
                # Display results
                st.subheader("Prediction Results")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted ROAS", f"{predicted_roas:.2f}")
                    if predicted_roas > 2:
                        st.success("✅ Excellent ROAS (>2.0)")
                    elif predicted_roas > 1:
                        st.info("⚠️ Moderate ROAS (1.0-2.0)")
                    else:
                        st.error("❌ Poor ROAS (<1.0)")
                
                with col2:
                    st.metric("Predicted Revenue", f"${predicted_revenue:,.2f}")
                    st.metric("Profit/Loss", f"${predicted_revenue - ad_spend:,.2f}")
                    
            except Exception as e:
                st.error(f"Error making prediction: {e}")
    
    def show_budget_optimizer(self, df):
        st.title("💰 Budget Allocation Optimizer")
        
        if df.empty:
            st.warning("No data available for the selected filters")
            return
        
        # Current allocation
        st.subheader("Current Budget Allocation")
        
        try:
            current_allocation = df.groupby('platform')['ad_spend'].sum()
            
            if not current_allocation.empty:
                fig = px.pie(values=current_allocation.values, 
                             names=current_allocation.index,
                             title="Current Budget Distribution")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No budget allocation data available")
        except Exception as e:
            st.error(f"Error creating allocation chart: {e}")
        
        # Optimization
        st.subheader("Optimized Budget Allocation")
        
        total_budget = st.number_input(
            "Total Monthly Budget ($)",
            min_value=10000,
            value=config['optimization']['total_budget'],
            step=5000
        )
        
        if st.button("Optimize Budget Allocation"):
            with st.spinner("Calculating optimal allocation..."):
                try:
                    # Update config
                    config['optimization']['total_budget'] = total_budget
                    
                    # Get optimized allocation
                    optimized = self.budget_optimizer.optimize_allocation(df)
                    
                    # Calculate predicted results
                    platform_efficiency = {}
                    for platform in df['platform'].unique():
                        platform_df = df[df['platform'] == platform]
                        total_spend = platform_df['ad_spend'].sum()
                        total_revenue = platform_df['revenue'].sum()
                        if total_spend > 0:
                            platform_efficiency[platform] = total_revenue / total_spend
                        else:
                            platform_efficiency[platform] = 1.5  # Default
                    
                    predicted_revenue = sum(
                        budget * platform_efficiency.get(platform, 1.5)
                        for platform, budget in optimized.items()
                    )
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Total Budget", f"${total_budget:,.0f}")
                        st.metric("Predicted Revenue", f"${predicted_revenue:,.0f}")
                        st.metric("Predicted ROAS", f"{predicted_revenue/total_budget:.2f}")
                    
                    with col2:
                        st.subheader("Recommended Allocation")
                        for platform, budget in optimized.items():
                            percentage = (budget / total_budget) * 100
                            st.write(f"**{platform}:** ${budget:,.0f} ({percentage:.1f}%)")
                    
                    # Comparison chart
                    comparison_data = pd.DataFrame({
                        'Platform': list(current_allocation.index) + list(optimized.keys()),
                        'Budget': list(current_allocation.values) + list(optimized.values()),
                        'Type': ['Current'] * len(current_allocation) + ['Optimized'] * len(optimized)
                    })
                    
                    fig = px.bar(comparison_data, x='Platform', y='Budget', color='Type',
                               barmode='group', title="Current vs Optimized Allocation")
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error optimizing budget: {e}")
        
        # Scenario simulation - FIXED: Use actual platform names
        st.subheader("Scenario Simulation")
        
        # Get actual platform names
        actual_platforms = df['platform'].unique().tolist()
        
        if len(actual_platforms) >= 1:
            col1, col2, col3 = st.columns(3)
            
            platform_budgets = {}
            for i, platform in enumerate(actual_platforms[:3]):  # Max 3 platforms
                if i == 0:
                    with col1:
                        default_val = 40000 if len(actual_platforms) > 0 else 10000
                        platform_budgets[platform] = st.number_input(
                            f"{platform} Budget", 
                            value=default_val, 
                            step=5000
                        )
                elif i == 1:
                    with col2:
                        default_val = 35000 if len(actual_platforms) > 1 else 10000
                        platform_budgets[platform] = st.number_input(
                            f"{platform} Budget", 
                            value=default_val, 
                            step=5000
                        )
                elif i == 2:
                    with col3:
                        default_val = 25000 if len(actual_platforms) > 2 else 10000
                        platform_budgets[platform] = st.number_input(
                            f"{platform} Budget", 
                            value=default_val, 
                            step=5000
                        )
            
            if st.button("Simulate Scenario"):
                try:
                    scenarios = {'custom_scenario': platform_budgets}
                    results = self.budget_optimizer.simulate_scenarios(df, scenarios)
                    
                    st.subheader("Simulation Results")
                    
                    results_df = pd.DataFrame.from_dict(results, orient='index')
                    st.dataframe(results_df.style.format({
                        'predicted_revenue': '${:,.0f}',
                        'predicted_roas': '{:.2f}'
                    }))
                except Exception as e:
                    st.error(f"Error simulating scenario: {e}")
    
    def show_campaign_diagnostics(self, df):
        st.title("📋 Campaign Performance Diagnostics")
        
        if df.empty:
            st.warning("No data available for the selected filters")
            return
        
        # Performance thresholds
        st.subheader("Performance Thresholds")
        
        col1, col2 = st.columns(2)
        
        with col1:
            roas_threshold = st.slider(
                "ROAS Warning Threshold",
                min_value=0.0,
                max_value=5.0,
                value=1.0,
                step=0.1
            )
        
        with col2:
            cpa_threshold = st.slider(
                "CPA Warning Threshold ($)",
                min_value=10,
                max_value=200,
                value=50,
                step=5
            )
        
        # Calculate campaign performance
        try:
            campaign_performance = df.groupby([
                'platform', 'campaign_type', 'industry', 'country'
            ]).agg({
                'ad_spend': 'sum',
                'revenue': 'sum',
                'conversions': 'sum',
                'ROAS': 'mean',
                'CPA': 'mean',
                'CTR': 'mean'
            }).reset_index()
            
            # Add performance flags
            campaign_performance['performance_status'] = campaign_performance.apply(
                lambda row: '⚠️ Underperforming' if row['ROAS'] < roas_threshold or row['CPA'] > cpa_threshold else '✅ Good',
                axis=1
            )
            
            # Display table
            st.subheader("Campaign Performance Summary")
            
            # Add sorting
            sort_by = st.selectbox(
                "Sort by",
                options=['ROAS', 'CPA', 'ad_spend', 'revenue', 'conversions']
            )
            
            sort_order = st.radio("Sort order", ["Descending", "Ascending"])
            
            if sort_order == "Descending":
                campaign_performance = campaign_performance.sort_values(sort_by, ascending=False)
            else:
                campaign_performance = campaign_performance.sort_values(sort_by, ascending=True)
            
            # Format the table
            styled_df = campaign_performance.style.format({
                'ad_spend': '${:,.0f}',
                'revenue': '${:,.0f}',
                'ROAS': '{:.2f}',
                'CPA': '${:.2f}',
                'CTR': '{:.2%}'
            }).apply(
                lambda row: ['background-color: #ffcccc' if row['ROAS'] < roas_threshold else '' 
                            for _ in row],
                axis=1
            )
            
            st.dataframe(styled_df, use_container_width=True)
            
            # Export option
            csv = campaign_performance.to_csv(index=False)
            st.download_button(
                label="Download Campaign Data as CSV",
                data=csv,
                file_name="campaign_performance.csv",
                mime="text/csv"
            )
            
            # Underperforming campaigns
            underperforming = campaign_performance[
                (campaign_performance['ROAS'] < roas_threshold) | 
                (campaign_performance['CPA'] > cpa_threshold)
            ]
            
            if len(underperforming) > 0:
                st.subheader("🚨 Underperforming Campaigns (Require Attention)")
                
                for _, row in underperforming.iterrows():
                    with st.expander(f"{row['platform']} - {row['campaign_type']} - {row['industry']} - {row['country']}"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("ROAS", f"{row['ROAS']:.2f}")
                        with col2:
                            st.metric("CPA", f"${row['CPA']:.2f}")
                        with col3:
                            st.metric("Spend", f"${row['ad_spend']:,.0f}")
                        
                        # Recommendations
                        st.write("**Recommendations:**")
                        if row['ROAS'] < roas_threshold:
                            st.write("- Consider reducing budget or pausing campaign")
                            st.write("- Review targeting and creatives")
                            st.write("- Test different audience segments")
                        
                        if row['CPA'] > cpa_threshold:
                            st.write("- Optimize landing page for conversions")
                            st.write("- Adjust bidding strategy")
                            st.write("- Review funnel effectiveness")
            else:
                st.success("🎉 No underperforming campaigns found!")
                
        except Exception as e:
            st.error(f"Error in campaign diagnostics: {e}")

def main():
    try:
        dashboard = AdPerformanceDashboard()
        dashboard.run()
    except Exception as e:
        st.error(f"Error initializing dashboard: {e}")
        st.info("Please make sure to run the data processing pipeline first.")

if __name__ == "__main__":
    main()