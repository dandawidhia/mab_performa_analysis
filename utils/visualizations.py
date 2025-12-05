import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

def plot_allocation_pie(arm_alloc, title, top_n=5):
    """Plot top N arms allocation as pie chart"""
    top_arms = arm_alloc.nlargest(top_n, 'allocation_pct').copy()
    other_pct = arm_alloc[~arm_alloc['arm'].isin(top_arms['arm'])]['allocation_pct'].sum()
    
    if other_pct > 0:
        other_row = pd.DataFrame({
            'arm': ['Others'],
            'allocation_pct': [other_pct]
        })
        top_arms = pd.concat([top_arms, other_row], ignore_index=True)
    
    fig = go.Figure(data=[go.Pie(
        labels=top_arms['arm'],
        values=top_arms['allocation_pct'],
        hole=0.3,
        textinfo='label+percent',
        textposition='auto'
    )])
    
    fig.update_layout(
        title=title,
        height=400,
        showlegend=True
    )
    
    return fig

def plot_allocation_bar(arm_alloc, title, top_n=5):
    """Plot top N arms allocation as horizontal bar chart"""
    top_arms = arm_alloc.nlargest(top_n, 'allocation_pct').copy()
    other_pct = arm_alloc[~arm_alloc['arm'].isin(top_arms['arm'])]['allocation_pct'].sum()
    
    if other_pct > 0:
        other_row = pd.DataFrame({
            'arm': ['Others'],
            'allocation_pct': [other_pct]
        })
        top_arms = pd.concat([top_arms, other_row], ignore_index=True)
    
    top_arms = top_arms.sort_values('allocation_pct', ascending=True)
    
    fig = go.Figure(data=[go.Bar(
        x=top_arms['allocation_pct'],
        y=top_arms['arm'],
        orientation='h',
        text=top_arms['allocation_pct'].apply(lambda x: f'{x:.1f}%'),
        textposition='auto',
        marker=dict(
            color=top_arms['allocation_pct'],
            colorscale='Blues',
            showscale=False
        ),
        hovertemplate='<b>%{y}</b><br>Allocation: %{x:.2f}%<extra></extra>'
    )])
    
    fig.update_layout(
        title=title,
        xaxis_title="Allocation (%)",
        yaxis_title="Arm",
        height=400,
        showlegend=False,
        xaxis=dict(range=[0, max(top_arms['allocation_pct']) * 1.1])
    )
    
    return fig

def plot_stacked_area(thompson_alloc, ucb_alloc, top_n=5):
    """Plot top N arms stacked area comparison (100% fill)"""
    # Get top N arms from Thompson
    thompson_arm_total = thompson_alloc.groupby('arm')['user_count'].sum()
    top_arms = thompson_arm_total.sort_values(ascending=False).head(top_n).index.tolist()
    
    # Prepare daily proportion data
    t_data = []
    for date in sorted(thompson_alloc['created_date'].unique()):
        day_data = thompson_alloc[thompson_alloc['created_date'] == date]
        total_users = day_data['user_count'].sum()
        
        for arm in top_arms:
            arm_users = day_data[day_data['arm'] == arm]['user_count'].sum()
            prop = arm_users / total_users if total_users > 0 else 0
            t_data.append({
                'created_date': date,
                'arm': arm,
                'proportion': prop
            })
    
    u_data = []
    for date in sorted(ucb_alloc['created_date'].unique()):
        day_data = ucb_alloc[ucb_alloc['created_date'] == date]
        total_users = day_data['recommended_users'].sum()
        
        for arm in top_arms:
            arm_users = day_data[day_data['arm'] == arm]['recommended_users'].sum()
            prop = arm_users / total_users if total_users > 0 else 0
            u_data.append({
                'created_date': date,
                'arm': arm,
                'proportion': prop
            })
    
    df_t = pd.DataFrame(t_data)
    df_u = pd.DataFrame(u_data)
    
    piv_t = df_t.pivot(index='created_date', columns='arm', values='proportion').fillna(0)
    piv_u = df_u.pivot(index='created_date', columns='arm', values='proportion').fillna(0)
    
    # Get common date range
    common_idx = piv_t.index.intersection(piv_u.index)
    piv_t = piv_t.loc[common_idx]
    piv_u = piv_u.loc[common_idx]
    
    # Get all dates
    all_dates = pd.date_range(common_idx.min(), common_idx.max(), freq="D")
    
    # Reindex dan forward fill
    piv_t = piv_t.reindex(all_dates).ffill().fillna(0)
    piv_u = piv_u.reindex(all_dates).ffill().fillna(0)
    
    # Normalize to 100%
    piv_t = piv_t.div(piv_t.sum(axis=1).replace(0, 1), axis=0)
    piv_u = piv_u.div(piv_u.sum(axis=1).replace(0, 1), axis=0)
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Thompson - Top-5 Arms (100%)',
                       'UCB Backtest - Top-5 Arms (100%)'),
        vertical_spacing=0.12,
        row_heights=[0.5, 0.5]
    )
    
    colors = px.colors.qualitative.Set2[:len(top_arms)]
    
    for i, arm in enumerate(top_arms):
        if arm in piv_t.columns:
            fig.add_trace(
                go.Scatter(
                    x=piv_t.index,
                    y=piv_t[arm],
                    name=arm,
                    mode='lines',
                    stackgroup='thompson',
                    fillcolor=colors[i],
                    line=dict(width=0.5, color=colors[i]),
                    showlegend=True,
                    legendgroup='1'
                ),
                row=1, col=1
            )
    
    for i, arm in enumerate(top_arms):
        if arm in piv_u.columns:
            fig.add_trace(
                go.Scatter(
                    x=piv_u.index,
                    y=piv_u[arm],
                    name=arm,
                    mode='lines',
                    stackgroup='ucb',
                    fillcolor=colors[i],
                    line=dict(width=0.5, color=colors[i]),
                    showlegend=False,
                    legendgroup='2'
                ),
                row=2, col=1
            )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Proportion", row=1, col=1, range=[0, 1])
    fig.update_yaxes(title_text="Proportion", row=2, col=1, range=[0, 1])
    
    fig.update_layout(
        height=700,
        hovermode='x unified',
        legend=dict(
            title="Arm",
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    return fig

def plot_cumulative_rewards(thompson_daily, ucb_daily):
    """Plot cumulative rewards comparison"""
    common_dates = set(thompson_daily['created_date']) & set(ucb_daily['created_date'])
    
    thompson_filtered = thompson_daily[thompson_daily['created_date'].isin(common_dates)].sort_values('created_date')
    ucb_filtered = ucb_daily[ucb_daily['created_date'].isin(common_dates)].sort_values('created_date')
    
    thompson_filtered['cumulative_rewards'] = thompson_filtered['reward_count'].cumsum()
    ucb_filtered['cumulative_rewards'] = ucb_filtered['ucb_rewards'].cumsum()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=thompson_filtered['created_date'],
        y=thompson_filtered['cumulative_rewards'],
        name='Thompson (Actual)',
        mode='lines',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=ucb_filtered['created_date'],
        y=ucb_filtered['cumulative_rewards'],
        name='UCB (Backtest)',
        mode='lines',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title='Cumulative Rewards Over Time',
        xaxis_title='Date',
        yaxis_title='Cumulative Rewards',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def plot_daily_cr(thompson_daily, ucb_daily):
    """Plot daily conversion rate comparison"""
    common_dates = set(thompson_daily['created_date']) & set(ucb_daily['created_date'])
    
    thompson_filtered = thompson_daily[thompson_daily['created_date'].isin(common_dates)].sort_values('created_date')
    ucb_filtered = ucb_daily[ucb_daily['created_date'].isin(common_dates)].sort_values('created_date')
    
    thompson_filtered['cr'] = thompson_filtered['reward_count'] / thompson_filtered['user_count'].replace(0, 1)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=thompson_filtered['created_date'],
        y=thompson_filtered['cr'] * 100,
        name='Thompson (Actual)',
        mode='lines+markers',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=ucb_filtered['created_date'],
        y=(ucb_filtered['ucb_rewards'] / ucb_filtered['ucb_users'].replace(0, 1)) * 100,
        name='UCB (Backtest)',
        mode='lines+markers',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title='Daily Conversion Rate Comparison',
        xaxis_title='Date',
        yaxis_title='Conversion Rate (%)',
        height=400,
        hovermode='x unified'
    )
    
    return fig