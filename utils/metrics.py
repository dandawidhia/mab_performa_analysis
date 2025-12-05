import pandas as pd
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

def calculate_allocation_metrics(actual_alloc, ucb_alloc):
    """
    Calculate comprehensive allocation comparison metrics
    
    Args:
        actual_alloc: Thompson Sampling allocation DataFrame
        ucb_alloc: UCB allocation DataFrame
        
    Returns:
        tuple: (alloc_metrics DataFrame, summary dict)
    """
    # Ensure datetime
    actual_alloc = actual_alloc.copy()
    ucb_alloc = ucb_alloc.copy()
    actual_alloc['created_date'] = pd.to_datetime(actual_alloc['created_date'])
    ucb_alloc['created_date'] = pd.to_datetime(ucb_alloc['created_date'])
    
    # Normalize proportions
    actual_alloc['prop'] = actual_alloc.groupby(['created_date', 'campaign_base'])['prop'].transform(
        lambda x: x / (x.sum() if x.sum() > 0 else 1)
    )
    
    if 'recommended_proportion' in ucb_alloc.columns:
        ucb_alloc['prop_ucb'] = ucb_alloc['recommended_proportion']
    else:
        ucb_alloc['prop_ucb'] = ucb_alloc.groupby(['created_date', 'campaign_base'])['recommended_users'].transform(
            lambda x: x / (x.sum() if x.sum() > 0 else 1)
        )
    
    ucb_alloc['prop_ucb'] = ucb_alloc.groupby(['created_date', 'campaign_base'])['prop_ucb'].transform(
        lambda x: x / (x.sum() if x.sum() > 0 else 1)
    )
    
    # Merge with outer join
    cmp = pd.merge(
        actual_alloc[['created_date', 'campaign_base', 'arm', 'prop']],
        ucb_alloc[['created_date', 'campaign_base', 'arm', 'prop_ucb']],
        on=['created_date', 'campaign_base', 'arm'],
        how='outer'
    ).fillna({'prop': 0.0, 'prop_ucb': 0.0})
    
    # Metric functions
    def jsd_metric(p, q):
        p = np.asarray(p, float)
        q = np.asarray(q, float)
        s1, s2 = p.sum(), q.sum()
        if s1 == 0 and s2 == 0:
            return 0.0
        if s1 == 0:
            p = np.zeros_like(q)
        if s2 == 0:
            q = np.zeros_like(p)
        p = p / max(p.sum(), 1e-12)
        q = q / max(q.sum(), 1e-12)
        return (jensenshannon(p, q, base=2) ** 2)
    
    def rank_corr_metric(p, q):
        corr = spearmanr(p, q).correlation
        return 0.0 if np.isnan(corr) else corr
    
    def topk_overlap_metric(p_series, q_series, k=3):
        top_p = set(p_series.sort_values(ascending=False).head(k).index)
        top_q = set(q_series.sort_values(ascending=False).head(k).index)
        return len(top_p & top_q) / float(k)
    
    def entropy_metric(p):
        p = np.asarray(p, float)
        s = p.sum()
        if s <= 0:
            return 0.0
        p = p / s
        p = np.clip(p, 1e-12, 1.0)
        return float(-(p * np.log(p)).sum())
    
    def dominance_metric(p):
        p = np.asarray(p, float)
        s = p.sum()
        if s <= 0:
            return 0.0
        p = p / s
        return float(p.max())
    
    # Calculate metrics per (date, campaign)
    rows = []
    for (dt, camp), g in cmp.groupby(['created_date', 'campaign_base']):
        p_ts = g['prop'].values
        p_ucb = g['prop_ucb'].values
        
        jsd = jsd_metric(p_ts, p_ucb)
        rc = rank_corr_metric(p_ts, p_ucb)
        
        s_ts = pd.Series(g['prop'].values, index=g['arm'].astype(str))
        s_ucb = pd.Series(g['prop_ucb'].values, index=g['arm'].astype(str))
        top3 = topk_overlap_metric(s_ts, s_ucb, k=3)
        
        ent_ts = entropy_metric(p_ts)
        ent_ucb = entropy_metric(p_ucb)
        dom_ts = dominance_metric(p_ts)
        dom_ucb = dominance_metric(p_ucb)
        
        rows.append({
            'created_date': dt,
            'campaign_base': camp,
            'jsd': jsd,
            'rank_corr': rc,
            'top3_overlap': top3,
            'entropy_ts': ent_ts,
            'entropy_ucb': ent_ucb,
            'dominance_ts': dom_ts,
            'dominance_ucb': dom_ucb,
        })
    
    alloc_metrics = pd.DataFrame(rows).sort_values(['created_date', 'campaign_base'])
    
    # Summary statistics
    summary = {
        'JSD_mean': alloc_metrics['jsd'].mean(),
        'JSD_median': alloc_metrics['jsd'].median(),
        'rank_corr_mean': alloc_metrics['rank_corr'].mean(),
        'top3_overlap_mean': alloc_metrics['top3_overlap'].mean(),
        'entropy_ts_mean': alloc_metrics['entropy_ts'].mean(),
        'entropy_ucb_mean': alloc_metrics['entropy_ucb'].mean(),
        'dominance_ts_mean': alloc_metrics['dominance_ts'].mean(),
        'dominance_ucb_mean': alloc_metrics['dominance_ucb'].mean(),
    }
    
    return alloc_metrics, summary