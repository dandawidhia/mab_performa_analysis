import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Import utility modules
from utils.data_processing import (
    load_data_file, 
    get_data_metadata, 
    validate_data, 
    preprocess_data,
    normalize_arms
)
from utils.analysis import (
    get_thompson_allocation, 
    run_ucb_backtest_with_lib, 
    counterfactual_ucb_rewards
)
from utils.metrics import calculate_allocation_metrics
from utils.visualizations import (
    plot_allocation_bar,
    plot_stacked_area,
    plot_cumulative_rewards,
    plot_daily_cr
)

# ============================
# CONFIG & SETUP
# ============================
st.set_page_config(
    page_title="Thompson Sampling vs UCB Backtest",
    page_icon="🎯",
    layout="wide"
)

# ============================
# MAIN APP
# ============================
def main():
    st.title("Thompson Sampling vs UCB Backtest Analysis")
    
    # ============================
    # FILE UPLOAD SECTION
    # ============================
    st.sidebar.header("Data Upload")
    
    uploaded_file = st.sidebar.file_uploader(
        "Upload your data file",
        type=['csv', 'parquet', 'xlsx', 'xls'],
        help="Supported formats: CSV, Parquet, Excel"
    )
    
    if uploaded_file is None:
        st.info("Please upload a data file to begin analysis")
        
        with st.expander("Required Data Format"):
            st.markdown("""
            Your data file must contain the following columns:
            
            **Required Columns:**
            - `user_count`: Number of users
            - `reward_count`: Number of conversions/rewards
            - `created_date`: Date of the record
            - `arm`: Treatment arm identifier (e.g., ET01, control) OR
            - `nama_segmen`: Segment name containing arm information
            """)
        return
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_data_file(uploaded_file)
    
    if df is None:
        return
    
    # Validate data
    is_valid, errors = validate_data(df)
    if not is_valid:
        st.error("❌ Data validation failed:")
        for error in errors:
            st.error(f"  • {error}")
        return
    
    # Get metadata
    metadata = get_data_metadata(df)
    
    # df, arm_mapping = rename_arms(df)
    df, arm_map = normalize_arms(df)
    
    # Display data information
    with st.expander("Data Information", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", f"{metadata['rows']:,}")
        col2.metric("Campaigns", metadata['n_campaigns'])
        col3.metric("Arms", metadata['n_arms'])
        
        if metadata['date_range']['min'] and metadata['date_range']['max']:
            date_range_str = f"{metadata['date_range']['min'].date()} to {metadata['date_range']['max'].date()}"
            col4.metric("Date Range", date_range_str)
        
        # # Show sample data
        # st.markdown("**Sample Data (first 5 rows):**")
        # st.dataframe(df.head(), use_container_width=True)
    
    # ============================
    # PREPROCESSING OPTIONS
    # ============================
    with st.sidebar:
        st.markdown("---")
        st.header("Configuration")
        st.subheader("Data Preprocessing")
        
        min_arms = st.number_input("Min Arms per Campaign", min_value=2, value=2)
        min_records = st.number_input("Min Records per Campaign", min_value=5, value=10)
        
        sample_size = st.number_input(
            "Sample Size (0 = all)", 
            min_value=0, 
            value=0, 
            step=1000,
            help="Limit analysis to N records for faster processing. 0 = use all data."
        )
        
        if sample_size == 0:
            sample_size = None
        
        st.subheader("UCB Parameters")
        exploration_param = st.slider("Exploration Parameter", 0.5, 5.0, 2.0, 0.1)
        discount_factor = st.slider("Discount Factor", 0.90, 1.0, 0.99, 0.01)
        train_window = st.number_input("Training Window (days)", min_value=3, value=7)
    
    # Preprocess data
    with st.spinner("Preprocessing data..."):
        preprocessed = preprocess_data(
            df, 
            min_arms=min_arms,
            min_records=min_records,
            sample_size=sample_size,
            apply_filters=True
        )
    
    if preprocessed.empty:
        st.error("❌ No data remaining after preprocessing. Try adjusting your filters.")
        return
    
    preprocessed['arm_original'] = preprocessed['arm']
    preprocessed['arm'] = preprocessed['arm'].map(lambda x: arm_map.get(x, x))
    
    # ============================
    # TABS
    # ============================
    tab1, tab2 = st.tabs(["Thompson Overview", "UCB Comparison"])
    
    # ============================
    # TAB 1: THOMPSON OVERVIEW
    # ============================
    with tab1:
        st.header("Thompson Sampling - Current Performance")
        
        thompson_alloc, thompson_daily = get_thompson_allocation(df)
        
        # Metrics
        st.subheader("Overall Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        total_users = int(thompson_alloc['user_count'].sum())
        total_rewards = int(thompson_alloc['reward_count'].sum())
        overall_cr = total_rewards / total_users if total_users > 0 else 0
        n_arms = len(thompson_alloc)
        
        col1.metric("Total Users", f"{total_users:,}")
        col2.metric("Total Rewards", f"{total_rewards:,}")
        col3.metric("Overall CR", f"{overall_cr:.4f}")
        col4.metric("Active Arms", n_arms)
        
        # Allocation visualization
        st.subheader("Arm Allocation Distribution")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            fig_bar = plot_allocation_bar(thompson_alloc, "Top 5 Arms Allocation", top_n=5)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            st.markdown("**Top 10 Arms by Allocation**")
            top10 = thompson_alloc.nlargest(10, 'allocation_pct')[['arm', 'user_count', 'reward_count', 'allocation_pct', 'conversion_rate']].copy()
            top10['allocation_pct'] = top10['allocation_pct'].apply(lambda x: f"{x:.2f}%")
            top10['conversion_rate'] = top10['conversion_rate'].apply(lambda x: f"{x:.4f}")
            top10.columns = ['Arm', 'Users', 'Rewards', 'Allocation %', 'CR']
            st.dataframe(top10, hide_index=True, use_container_width=True)
        
        # Daily performance
        st.subheader("Daily Performance")
        thompson_daily_agg = df.groupby('created_date').agg({
            'user_count': 'sum',
            'reward_count': 'sum'
        }).reset_index()
        thompson_daily_agg['cr'] = thompson_daily_agg['reward_count'] / thompson_daily_agg['user_count'].replace(0, 1)
        
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Scatter(
            x=thompson_daily_agg['created_date'],
            y=thompson_daily_agg['cr'] * 100,
            mode='lines+markers',
            name='Conversion Rate',
            line=dict(color='blue', width=2)
        ))
        fig_daily.update_layout(
            title='Daily Conversion Rate - Thompson Sampling',
            xaxis_title='Date',
            yaxis_title='Conversion Rate (%)',
            height=400
        )
        st.plotly_chart(fig_daily, use_container_width=True)
    
    # ============================
    # TAB 2: UCB COMPARISON
    # ============================
    with tab2:
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.info(f"Using preprocessed data: **{len(df):,} rows**")
        
        with col2:
            run_backtest = st.button("Run UCB Backtest", type="primary", use_container_width=True)
        
        if run_backtest or 'backtest_results' in st.session_state:
            
            if run_backtest:
                with st.spinner("Running UCB backtest with MAB library..."):
                    # Run Thompson analysis
                    thompson_alloc, thompson_daily_arm = get_thompson_allocation(preprocessed)
                    
                    # Run UCB backtest
                    ucb_alloc = run_ucb_backtest_with_lib(
                        preprocessed,
                        exploration_param=exploration_param,
                        discount_factor=discount_factor,
                        train_window=train_window
                    )
                    
                    if ucb_alloc.empty:
                        st.error("❌ UCB backtest failed. Check if data has sufficient training window.")
                        return
                    
                    # Calculate rewards
                    ucb_details, ucb_daily = counterfactual_ucb_rewards(preprocessed, ucb_alloc)
                    
                    # Thompson daily aggregation
                    thompson_daily_full = df.groupby('created_date').agg({
                        'user_count': 'sum',
                        'reward_count': 'sum'
                    }).reset_index()
                    
                    # Calculate allocation metrics
                    alloc_metrics, summary_alloc = calculate_allocation_metrics(thompson_daily_arm, ucb_alloc)
                    
                    # Store in session state
                    st.session_state.backtest_results = {
                        'thompson_alloc': thompson_alloc,
                        'thompson_daily': thompson_daily_full,
                        'thompson_daily_arm': thompson_daily_arm,
                        'ucb_alloc': ucb_alloc,
                        'ucb_daily': ucb_daily,
                        'ucb_details': ucb_details,
                        'alloc_metrics': alloc_metrics,
                        'summary_alloc': summary_alloc
                    }
                    
                    st.success("✅ Backtest completed!")
            
            # Retrieve results
            results = st.session_state.backtest_results
            thompson_alloc = results['thompson_alloc']
            thompson_daily = results['thompson_daily']
            thompson_daily_arm = results['thompson_daily_arm']
            ucb_alloc = results['ucb_alloc']
            ucb_daily = results['ucb_daily']
            ucb_details = results['ucb_details']
            alloc_metrics = results['alloc_metrics']
            summary_alloc = results['summary_alloc']
            
            # ============================
            # SECTION 1: OVERALL PERFORMANCE
            # ============================
            st.subheader("Overall Performance Comparison")
            
            # Find common dates
            common_dates = set(thompson_daily['created_date']) & set(ucb_daily['created_date'])
            thompson_common = thompson_daily[thompson_daily['created_date'].isin(common_dates)]
            ucb_common = ucb_daily[ucb_daily['created_date'].isin(common_dates)]
            
            col1, col2, col3 = st.columns(3)
            
            # Thompson metrics
            t_users = int(thompson_common['user_count'].sum())
            t_rewards = int(thompson_common['reward_count'].sum())
            t_cr = t_rewards / t_users if t_users > 0 else 0
            
            # UCB metrics
            u_users = int(ucb_common['ucb_users'].sum())
            u_rewards = int(ucb_common['ucb_rewards'].sum())
            u_cr = u_rewards / u_users if u_users > 0 else 0
            
            with col1:
                st.metric("Thompson Total Users", f"{t_users:,}")
                st.metric("UCB Total Users", f"{u_users:,}", delta=f"{u_users - t_users:,}")
            
            with col2:
                st.metric("Thompson Total Rewards", f"{t_rewards:,}")
                st.metric("UCB Total Rewards", f"{u_rewards:,}", delta=f"{u_rewards - t_rewards:,}")
            
            with col3:
                st.metric("Thompson Overall CR", f"{t_cr:.4f}")
                st.metric("UCB Overall CR", f"{u_cr:.4f}", delta=f"{u_cr - t_cr:.4f}")
            
            # ============================
            # SECTION 2: ALLOCATION COMPARISON
            # ============================
            st.markdown("---")
            st.subheader("Allocation Comparison - Top 5 Arms")
            
            fig_stacked = plot_stacked_area(thompson_daily_arm, ucb_details, top_n=5)
            st.plotly_chart(fig_stacked, use_container_width=True)
            
            # ============================
            # SECTION 3: Detailed allocation table
            # ============================
            st.markdown("---")
            st.subheader("Allocation Details")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Thompson Allocation (Top 10)**")
                t_top10 = thompson_alloc.nlargest(10, 'allocation_pct')[['arm', 'user_count', 'allocation_pct', 'conversion_rate']].copy()
                t_top10['allocation_pct'] = t_top10['allocation_pct'].apply(lambda x: f"{x:.2f}%")
                t_top10['conversion_rate'] = t_top10['conversion_rate'].apply(lambda x: f"{x:.4f}")
                t_top10.columns = ['Arm', 'Users', 'Allocation %', 'CR']
                st.dataframe(t_top10, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**UCB Allocation (Top 10)**")
                ucb_arm_summary = ucb_details.groupby('arm').agg({
                    'recommended_users': 'sum',
                    'simulated_rewards': 'sum'
                }).reset_index()
                ucb_arm_summary['allocation_pct'] = ucb_arm_summary['recommended_users'] / ucb_arm_summary['recommended_users'].sum() * 100
                ucb_arm_summary['conversion_rate'] = ucb_arm_summary['simulated_rewards'] / ucb_arm_summary['recommended_users'].replace(0, 1)
                
                u_top10 = ucb_arm_summary.nlargest(10, 'allocation_pct')[['arm', 'recommended_users', 'allocation_pct', 'conversion_rate']].copy()
                u_top10['recommended_users'] = u_top10['recommended_users'].apply(lambda x: int(x))
                u_top10['allocation_pct'] = u_top10['allocation_pct'].apply(lambda x: f"{x:.2f}%")
                u_top10['conversion_rate'] = u_top10['conversion_rate'].apply(lambda x: f"{x:.4f}")
                u_top10.columns = ['Arm', 'Users', 'Allocation %', 'CR']
                st.dataframe(u_top10, hide_index=True, use_container_width=True)
            
            # ============================
            # SECTION 4: PERFORMANCE OVER TIME
            # ============================
            st.markdown("---")
            st.subheader("Performance Over Time")
            
            ucb_daily['ucb_rewards'] = ucb_daily['ucb_rewards'].apply(lambda x: int(x))  
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cum = plot_cumulative_rewards(thompson_daily, ucb_daily)
                st.plotly_chart(fig_cum, use_container_width=True)
            
            with col2:
                fig_cr = plot_daily_cr(thompson_daily, ucb_daily)
                st.plotly_chart(fig_cr, use_container_width=True)
            
            # ============================
            # SECTION 5: ALLOCATION METRICS SUMMARY
            # ============================
            st.markdown("---")
            st.subheader("Allocation Metrics Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Jensen-Shannon Divergence", f"{summary_alloc['JSD_mean']:.4f}",
                         help="Lower = more similar distributions. 0 = identical, 1 = completely different")
            
            with col2:
                st.metric("Rank Correlation", f"{summary_alloc['rank_corr_mean']:.4f}",
                         help="Higher = arms ranked similarly. 1 = perfect agreement, -1 = opposite")
            
            with col3:
                st.metric("Top-3 Overlap", f"{summary_alloc['top3_overlap_mean']:.2%}",
                         help="Proportion of top-3 arms that overlap between algorithms")
            
            with col4:
                delta_entropy = summary_alloc['entropy_ucb_mean'] - summary_alloc['entropy_ts_mean']
                st.metric("Entropy Difference", f"{delta_entropy:+.4f}",
                         help="Positive = UCB explores more. Higher entropy = more diverse allocation")
            
            # Detailed metrics table
            with st.expander("Detailed Metrics Interpretation"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Exploration vs Exploitation**")
                    exp_df = pd.DataFrame([
                        {
                            'Metric': 'Entropy (Thompson)',
                            'Value': f"{summary_alloc['entropy_ts_mean']:.4f}",
                            'Interpretation': 'Higher = more exploration'
                        },
                        {
                            'Metric': 'Entropy (UCB)',
                            'Value': f"{summary_alloc['entropy_ucb_mean']:.4f}",
                            'Interpretation': 'Higher = more exploration'
                        }
                        # {
                        #     'Metric': 'Dominance (Thompson)',
                        #     'Value': f"{summary_alloc['dominance_ts_mean']:.4f}",
                        #     'Interpretation': 'Higher = more exploitation'
                        # },
                        # {
                        #     'Metric': 'Dominance (UCB)',
                        #     'Value': f"{summary_alloc['dominance_ucb_mean']:.4f}",
                        #     'Interpretation': 'Higher = more exploitation'
                        # }
                    ])
                    st.dataframe(exp_df, hide_index=True, use_container_width=True)
                
                with col2:
                    st.markdown("**Similarity Metrics**")
                    sim_df = pd.DataFrame([
                        {
                            'Metric': 'JSD (Mean)',
                            'Value': f"{summary_alloc['JSD_mean']:.4f}",
                            'Interpretation': '0 = identical, 1 = opposite'
                        },
                        # {
                        #     'Metric': 'JSD (Median)',
                        #     'Value': f"{summary_alloc['JSD_median']:.4f}",
                        #     'Interpretation': 'Median divergence'
                        # },
                        {
                            'Metric': 'Rank Correlation',
                            'Value': f"{summary_alloc['rank_corr_mean']:.4f}",
                            'Interpretation': '1 = same ranking, -1 = opposite'
                        },
                        {
                            'Metric': 'Top-3 Overlap',
                            'Value': f"{summary_alloc['top3_overlap_mean']:.2%}",
                            'Interpretation': '% of top arms that match'
                        }
                    ])
                    st.dataframe(sim_df, hide_index=True, use_container_width=True)
            
            # Time series of metrics
            st.markdown("---")
            st.subheader("Metrics Over Time")
            
            if not alloc_metrics.empty:
                daily_metrics = alloc_metrics.groupby('created_date').agg({
                    'jsd': 'mean',
                    'rank_corr': 'mean',
                    'top3_overlap': 'mean',
                    'entropy_ts': 'mean',
                    'entropy_ucb': 'mean'
                }).reset_index()
                
                daily_metrics['jsd'] = daily_metrics['jsd'].ffill()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_jsd = go.Figure()
                    fig_jsd.add_trace(go.Scatter(
                        x=daily_metrics['created_date'],
                        y=daily_metrics['jsd'],
                        mode='lines+markers',
                        name='JSD',
                        line=dict(color='orange', width=2)
                    ))
                    fig_jsd.update_layout(
                        title='Jensen-Shannon Divergence Over Time',
                        xaxis_title='Date',
                        yaxis_title='JSD',
                        height=350
                    )
                    st.plotly_chart(fig_jsd, use_container_width=True)
                
                with col2:
                    fig_ent = go.Figure()
                    fig_ent.add_trace(go.Scatter(
                        x=daily_metrics['created_date'],
                        y=daily_metrics['entropy_ts'],
                        mode='lines+markers',
                        name='Thompson',
                        line=dict(color='blue', width=2)
                    ))
                    fig_ent.add_trace(go.Scatter(
                        x=daily_metrics['created_date'],
                        y=daily_metrics['entropy_ucb'],
                        mode='lines+markers',
                        name='UCB',
                        line=dict(color='red', width=2)
                    ))
                    fig_ent.update_layout(
                        title='Entropy Comparison (Exploration)',
                        xaxis_title='Date',
                        yaxis_title='Entropy',
                        height=350,
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig_ent, use_container_width=True)
            
        
            # ============================
            # SECTION 6: SUMMARY TABLE
            # ============================
            st.markdown("---")
            st.subheader("Summary Comparison")
            
            summary_data = []
            
            summary_data.append({
                'Algorithm': 'Thompson Sampling',
                'Total Users': f"{t_users:,}",
                'Total Rewards': f"{t_rewards:,}",
                'Overall CR': f"{t_cr:.4f}",
                'Unique Arms': len(thompson_alloc),
                'Top Arm %': f"{thompson_alloc['allocation_pct'].max():.2f}%",
                'Avg Entropy': f"{summary_alloc['entropy_ts_mean']:.4f}"
                # 'Avg Dominance': f"{summary_alloc['dominance_ts_mean']:.4f}"
            })
            
            summary_data.append({
                'Algorithm': 'UCB (Discounted)',
                'Total Users': f"{u_users:,}",
                'Total Rewards': f"{u_rewards:,}",
                'Overall CR': f"{u_cr:.4f}",
                'Unique Arms': len(ucb_arm_summary),
                'Top Arm %': f"{ucb_arm_summary['allocation_pct'].max():.2f}%",
                'Avg Entropy': f"{summary_alloc['entropy_ucb_mean']:.4f}"
                # 'Avg Dominance': f"{summary_alloc['dominance_ucb_mean']:.4f}"
            })
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
            
            # Performance delta
            st.markdown("---")
            st.markdown("**Performance Delta (UCB vs Thompson)**")
            col1, col2, col3 = st.columns(3)
            
            delta_rewards = u_rewards - t_rewards
            delta_cr = u_cr - t_cr
            delta_pct = ((u_rewards / t_rewards) - 1) * 100 if t_rewards > 0 else 0
            
            col1.metric("Reward Difference", f"{delta_rewards:,}", 
                       delta=f"{delta_pct:+.2f}%")
            col2.metric("CR Difference", f"{delta_cr:+.4f}")
            col3.metric("Days Compared", len(common_dates))
            # col4.metric("Similarity (1-JSD)", f"{1 - summary_alloc['JSD_mean']:.2%}")

if __name__ == "__main__":
    main()