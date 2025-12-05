import pandas as pd
import numpy as np
from datetime import timedelta
import streamlit as st
from utils.multi_armed_bandit import MultiArmedBandit

def get_thompson_allocation(df):
    """
    Calculate Thompson Sampling allocation from historical data
    
    Returns:
        tuple: (arm_alloc DataFrame, daily_arm DataFrame)
    """
    # Aggregate by date, campaign, and arm
    daily_arm = df.groupby(['created_date', 'campaign_base', 'arm']).agg({
        'user_count': 'sum',
        'reward_count': 'sum'
    }).reset_index()
    
    daily_arm['conversion_rate'] = daily_arm['reward_count'] / daily_arm['user_count'].replace(0, 1)
    
    # Calculate proportions
    daily_arm['prop'] = daily_arm.groupby(['created_date', 'campaign_base'])['user_count'].transform(
        lambda x: x / x.sum() if x.sum() > 0 else 0
    )
    
    # Get overall allocation
    arm_alloc = df.groupby('arm').agg({
        'user_count': 'sum',
        'reward_count': 'sum'
    }).reset_index()
    
    arm_alloc['allocation_pct'] = arm_alloc['user_count'] / arm_alloc['user_count'].sum() * 100
    arm_alloc['conversion_rate'] = arm_alloc['reward_count'] / arm_alloc['user_count'].replace(0, 1)
    
    return arm_alloc, daily_arm

def run_ucb_backtest_with_lib(df, exploration_param=2.0, discount_factor=0.99, train_window=7):
    """
    Run UCB backtest using MultiArmedBandit library
    
    Args:
        df: Input DataFrame
        exploration_param: UCB exploration parameter
        discount_factor: Discount factor untuk historical data
        train_window: Training window dalam hari
        
    Returns:
        DataFrame dengan UCB allocation recommendations
    """
    out = []
    sorted_df = df.sort_values(['campaign_base', 'created_date']).reset_index(drop=True)
    
    for camp in sorted_df['campaign_base'].unique():
        camp_df = sorted_df[sorted_df['campaign_base'] == camp].copy()
        
        if camp_df['arm'].nunique() <= 1:
            continue
        
        dates = sorted(camp_df['created_date'].unique())
        
        if len(dates) <= train_window:
            continue
        
        test_dates = dates[train_window:]
        
        for test_date in test_dates:
            train_start = test_date - timedelta(days=train_window)
            train_df = camp_df[
                (camp_df['created_date'] >= train_start) & 
                (camp_df['created_date'] < test_date)
            ].copy()
            
            test_df = camp_df[camp_df['created_date'] == test_date].copy()
            
            if train_df.empty or test_df.empty or train_df['arm'].nunique() <= 1:
                continue
            
            # Prepare for MAB library
            max_day = train_df['created_date'].max()
            train_df['campaign_unique_id'] = camp
            train_df['days_since_created_date'] = (max_day - train_df['created_date']).dt.days
            
            # Fit UCB with library
            try:
                bandit = MultiArmedBandit(train_df)
                rec = bandit.policy_discounted_ucb(
                    discount_factor=discount_factor,
                    exploration_param=exploration_param,
                    softmax_postprocess_factor=5,
                    method='C'
                ).copy()
                
                # Normalize proportions
                s = rec['recommended_proportion'].sum()
                if s > 0:
                    rec['recommended_proportion'] = rec['recommended_proportion'] / s
                else:
                    rec['recommended_proportion'] = 1.0 / max(len(rec), 1)
                
                # Scale to actual users
                total_users_today = test_df['user_count'].sum()
                rec['recommended_users'] = rec['recommended_proportion'] * total_users_today
                rec['created_date'] = test_date
                rec['campaign_base'] = camp
                
                out.append(rec[['created_date', 'campaign_base', 'arm', 
                               'recommended_proportion', 'recommended_users']])
                
            except Exception as e:
                st.warning(f"UCB failed for {camp} on {test_date.date()}: {e}")
                continue
    
    if not out:
        return pd.DataFrame(columns=['created_date', 'campaign_base', 'arm', 
                                    'recommended_proportion', 'recommended_users'])
    
    ucb_alloc = pd.concat(out, ignore_index=True)
    
    # Ensure exact sum equality (fix float drift)
    adj = ucb_alloc.groupby(['created_date', 'campaign_base'])['recommended_users'].transform('sum')
    tot = df.groupby(['created_date', 'campaign_base'])['user_count'].sum().rename('actual_total_users').reset_index()
    ucb_alloc = ucb_alloc.merge(tot, on=['created_date', 'campaign_base'], how='left')
    
    scale = np.where(adj > 0, ucb_alloc['actual_total_users'] / adj, 1.0)
    ucb_alloc['recommended_users'] = ucb_alloc['recommended_users'] * scale
    
    # Recalculate proportions
    ucb_alloc['recommended_proportion'] = ucb_alloc.groupby(
        ['created_date', 'campaign_base']
    )['recommended_users'].transform(
        lambda s: s / s.sum() if s.sum() > 0 else 0
    )
    
    return ucb_alloc

def counterfactual_ucb_rewards(sample_df, ucb_alloc):
    """
    Estimate UCB rewards using smoothed CR (Laplace smoothing)
    
    Returns:
        tuple: (ucb_details DataFrame, daily_ucb DataFrame)
    """
    # Smoothed CR per (date, campaign, arm)
    smoothed_cr = (
        sample_df.groupby(['created_date', 'campaign_base', 'arm'])[['user_count', 'reward_count']]
        .sum().reset_index()
        .assign(smoothed_cr=lambda d: (d['reward_count'] + 1.0) / (d['user_count'] + 2.0))
        [['created_date', 'campaign_base', 'arm', 'smoothed_cr']]
    )
    
    # Merge with UCB allocation
    ucb_details = ucb_alloc.merge(smoothed_cr, on=['created_date', 'campaign_base', 'arm'], how='left')
    ucb_details['chosen_cr'] = ucb_details['smoothed_cr'].fillna(0.0).clip(0.0, 1.0)
    ucb_details['simulated_rewards'] = ucb_details['recommended_users'] * ucb_details['chosen_cr']
    
    # Daily summary
    daily_ucb = (
        ucb_details.groupby('created_date')[['recommended_users', 'simulated_rewards']]
        .sum().rename(columns={'recommended_users': 'ucb_users', 'simulated_rewards': 'ucb_rewards'})
        .reset_index()
    )
    
    return ucb_details, daily_ucb