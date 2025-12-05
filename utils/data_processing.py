import pandas as pd
import numpy as np
import re
import streamlit as st

# Token pattern untuk ekstraksi arm
_TOKEN = r"(?i)(?:^|[_\-\s])(ET\d+|ARM\d+|CONTROL|CTRL|CTL)(?:[_\-\s]|$)"

def _normalize_arm_token(tok: str) -> str:
    """Normalize arm token ke format standar"""
    t = tok.upper()
    if t in {"CONTROL", "CTRL", "CTL"}:
        return "control"
    if t.startswith("ET") or t.startswith("ARM"):
        return t
    return "UNKNOWN"

def extract_arm(nama_segmen: str) -> str:
    """Extract arm identifier dari nama segmen"""
    s = str(nama_segmen)
    m = re.search(_TOKEN, s)
    if m:
        return _normalize_arm_token(m.group(1))
    
    # Fallback: cari ETxx atau CONTROL di mana pun sebagai kata utuh
    m2 = re.search(r"(?i)\b(ET\d+|ARM\d+|CONTROL|CTRL|CTL)\b", s)
    return _normalize_arm_token(m2.group(1)) if m2 else "UNKNOWN"

def extract_base_campaign(nama_segmen: str) -> str:
    """Extract base campaign name dengan mengganti arm token"""
    s = str(nama_segmen)
    return re.sub(_TOKEN, "_{placeholder_arm}_", s)

def load_data_file(uploaded_file):
    """
    Load data dari berbagai format file (CSV, Parquet, Excel)
    
    Args:
        uploaded_file: File yang diupload melalui Streamlit
        
    Returns:
        pd.DataFrame atau None jika gagal
    """
    try:
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension == 'parquet':
            df = pd.read_parquet(uploaded_file)
        elif file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(uploaded_file)
        else:
            st.error(f"Format file '{file_extension}' tidak didukung. Gunakan CSV, Parquet, atau Excel.")
            return None
        
        # Convert created_date ke datetime jika ada
        if 'created_date' in df.columns:
            df['created_date'] = pd.to_datetime(df['created_date'])
        
        # Simpan raw nama_segmen untuk debugging
        if 'nama_segmen' in df.columns and 'nama_segmen_raw' not in df.columns:
            df['nama_segmen_raw'] = df['nama_segmen']
        
        # Check existing columns
        has_arm = 'arm' in df.columns and df['arm'].notna().any()
        has_base = 'campaign_base' in df.columns and df['campaign_base'].notna().any()
        
        # Parse arm & campaign_base jika belum ada
        if not (has_arm and has_base):
            if 'nama_segmen' not in df.columns:
                st.error("Data harus memiliki kolom 'nama_segmen' atau 'arm'+'campaign_base'")
                return None
            
            # Check jika nama_segmen sudah berisi placeholder
            if df['nama_segmen'].astype(str).str.contains(r"\{placeholder_arm\}", regex=True).any():
                st.error("Kolom 'nama_segmen' sudah berisi '{placeholder_arm}'. "
                        "File ini pernah diproses sebelumnya. Mohon gunakan file asli.")
                return None
            
            # Build dari nama_segmen
            df['campaign_base'] = df['nama_segmen'].apply(extract_base_campaign)
            df['arm'] = df['nama_segmen'].apply(extract_arm)
        
        # Standardisasi label arm
        df['arm'] = df['arm'].astype(str)
        df['arm'] = df['arm'].replace({'CTRL': 'control', 'CTL': 'control', 'CONTROL': 'control'})
        
        # Konsistenkan kapitalisasi ET/ARM
        df.loc[df['arm'].str.match(r'(?i)^et\d+$', na=False), 'arm'] = df['arm'].str.upper()
        df.loc[df['arm'].str.match(r'(?i)^arm\d+$', na=False), 'arm'] = df['arm'].str.upper()
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def get_data_metadata(df):
    """
    Generate metadata dari dataframe
    
    Args:
        df: pandas DataFrame
        
    Returns:
        dict dengan metadata info
    """
    metadata = {
        'rows': len(df),
        'n_campaigns': df['campaign_base'].nunique() if 'campaign_base' in df.columns else 0,
        'n_arms': df['arm'].nunique() if 'arm' in df.columns else 0,
        'date_range': {
            'min': df['created_date'].min() if 'created_date' in df.columns else None,
            'max': df['created_date'].max() if 'created_date' in df.columns else None
        },
        'columns': list(df.columns),
        'has_required_columns': all(col in df.columns for col in ['user_count', 'reward_count'])
    }
    return metadata

def validate_data(df):
    """
    Validasi apakah dataframe memiliki kolom yang diperlukan
    
    Returns:
        tuple (is_valid: bool, error_messages: list)
    """
    errors = []
    
    required_columns = ['user_count', 'reward_count', 'created_date']
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        errors.append(f"Kolom wajib yang hilang: {', '.join(missing_cols)}")
    
    if 'arm' not in df.columns and 'nama_segmen' not in df.columns:
        errors.append("Data harus memiliki kolom 'arm' atau 'nama_segmen'")
    
    if 'campaign_base' not in df.columns and 'nama_segmen' not in df.columns:
        errors.append("Data harus memiliki kolom 'campaign_base' atau 'nama_segmen'")
    
    return len(errors) == 0, errors

def preprocess_data(
    df, 
    channel_filter=None, 
    min_arms=2, 
    min_records=10, 
    sample_size=None, 
    apply_filters=True
):
    """
    Preprocess dataframe dengan filtering dan sampling
    
    Args:
        df: Input DataFrame
        channel_filter: Filter untuk channel tertentu (e.g., "WHA")
        min_arms: Minimum jumlah arms per campaign
        min_records: Minimum jumlah records per campaign
        sample_size: Jumlah sample (None = ambil semua)
        apply_filters: Apakah apply filter atau tidak
        
    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()
    
    if apply_filters:
        # Filter by channel
        if 'nama_segmen' in df.columns and channel_filter:
            pat = rf'(^|_)({re.escape(channel_filter)})(_|$)'
            df = df[df['nama_segmen'].str.contains(pat, case=False, na=False, regex=True)].copy()
        
        # Ensure basic columns exist
        if 'campaign_base' not in df.columns or 'arm' not in df.columns:
            if 'nama_segmen' in df.columns:
                df['campaign_base'] = df['nama_segmen'].apply(extract_base_campaign)
                df['arm'] = df['nama_segmen'].apply(extract_arm)
            else:
                st.error("Butuh 'campaign_base' & 'arm' atau 'nama_segmen' untuk parsing.")
                return pd.DataFrame()
        
        # Filter: campaigns dengan minimal N arms
        arms_per_base = df.groupby('campaign_base')['arm'].nunique()
        valid_campaigns = arms_per_base[arms_per_base >= min_arms].index
        df = df[df['campaign_base'].isin(valid_campaigns)].copy()
        
        # Filter: campaigns dengan minimal N records
        rec_per_base = df.groupby('campaign_base').size()
        enough_records = rec_per_base[rec_per_base >= min_records].index
        df = df[df['campaign_base'].isin(enough_records)].copy()
    
    # Sort by date
    if 'created_date' in df.columns:
        df = df.sort_values(['campaign_base', 'created_date']).reset_index(drop=True)
    
    # Optional sampling
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).sort_values(
            ['campaign_base', 'created_date']
        ).reset_index(drop=True)
    
    return df

def normalize_arms(df):
    # Extract unique arms except 'control'
    arms = [a for a in df['arm'].unique() if str(a).lower() != "control"]
    arms = sorted(arms)

    # Create mapping
    arm_map = {arm: f"arm_{i+1}" for i, arm in enumerate(arms)}
    arm_map.update({"control": "control", "CONTROL": "control"})

    df['arm_original'] = df['arm']
    df['arm'] = df['arm'].map(lambda x: arm_map.get(x, x))

    return df, arm_map