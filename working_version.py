#!/usr/bin/env python3
"""
Comprehensive Data Engineering & ML Pipeline for Structural Wall Dataset
- Multiple imputation strategies
- Normalization techniques
- Baseline models: XGBoost, Random Forest
- Neural Additive Model (NAM)
"""

import os
import random

# Ensure headless matplotlib + writable cache (important on locked-down systems)
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_ROOT_DIR, ".matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns


def set_global_seed(seed: int) -> None:
    """Best-effort reproducibility across python/numpy (and downstream libs)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

# ============================================================================
# 1. DATA LOADING & CLEANING
# ============================================================================

def load_and_clean_data(filepath):
    """Load Excel file and clean column names."""
    # Read raw data (skip header rows)
    df_raw = pd.read_excel(filepath, header=None)
    
    # Data starts at row 3 (0-indexed)
    # Row 0-2 are headers with subheaders
    df = df_raw.iloc[3:].copy().reset_index(drop=True)
    
    # Define column names based on the structure observed
    columns = [
        'Paper_No', 'Specimen', 'Thickness_mm', 'Length_mm', 'Height_mm',
        'Shear_Span_Ratio', 'Aspect_Ratio', 'Walls_Cross_Section', 'Failure_Type',
        'Curvature_Type', 'Axial_Load_Ratio', 'fc_MPa', 'rho_bl_pct', 'fybl_MPa',
        'rho_sh_pct', 'rho_t_pct', 'fy_MPa', 'rho_l_pct', 'fyl_MPa',
        'Unknown_1', 'Loading_Protocol', 'Ab_Ag', 'lw_tw', 'Unknown_2',
        'rho_l_fyl_fc', 'rho_t_fyt_fc', 'rho_sh_fysh_fc', 'rho_bl_fybl_fc',
        'Unknown_3', 'Max_Shear_Force_kN', 'V_sqrt_fc'
    ]
    df.columns = columns
    
    # Drop completely empty/unknown columns
    drop_cols = ['Unknown_1', 'Unknown_2', 'Unknown_3', 'Loading_Protocol', 'Paper_No']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    # Convert numeric columns
    numeric_cols = [
        'Thickness_mm', 'Length_mm', 'Height_mm', 'Shear_Span_Ratio', 
        'Aspect_Ratio', 'Walls_Cross_Section', 'Failure_Type', 'Curvature_Type',
        'Axial_Load_Ratio', 'fc_MPa', 'rho_bl_pct', 'fybl_MPa', 'rho_sh_pct',
        'rho_t_pct', 'fy_MPa', 'rho_l_pct', 'fyl_MPa', 'Ab_Ag', 'lw_tw',
        'rho_l_fyl_fc', 'rho_t_fyt_fc', 'rho_sh_fysh_fc', 'rho_bl_fybl_fc',
        'Max_Shear_Force_kN', 'V_sqrt_fc'
    ]
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Drop rows where target is missing
    df = df.dropna(subset=['V_sqrt_fc'])
    
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    return df


# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================

def eda_report(df):
    """Generate EDA report."""
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    print(f"\nShape: {df.shape}")
    print(f"\nColumn Types:\n{df.dtypes}")
    
    print(f"\nMissing Values (%):")
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    print(missing_pct[missing_pct > 0])
    
    print(f"\nNumeric Summary Statistics:")
    numeric_df = df.select_dtypes(include=[np.number])
    print(numeric_df.describe().T[['count', 'mean', 'std', 'min', 'max']])
    
    return missing_pct


def plot_eda(df, save_path='eda_plots.png'):
    """Create EDA visualizations."""
    numeric_df = df.select_dtypes(include=[np.number])
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Missing values heatmap
    ax1 = axes[0, 0]
    missing = df.isnull()
    sns.heatmap(missing.iloc[:100, :], cbar=True, ax=ax1, cmap='viridis')
    ax1.set_title('Missing Values Pattern (First 100 rows)')
    ax1.set_xlabel('Features')
    ax1.set_ylabel('Samples')
    
    # 2. Target distribution
    ax2 = axes[0, 1]
    df['V_sqrt_fc'].hist(bins=50, ax=ax2, edgecolor='black', alpha=0.7)
    ax2.set_title('Target Distribution: V/sqrt(fc)')
    ax2.set_xlabel('V/sqrt(fc)')
    ax2.set_ylabel('Frequency')
    
    # 3. Correlation heatmap (top features)
    ax3 = axes[1, 0]
    top_numeric = numeric_df.dropna(axis=1, how='all').iloc[:, :12]
    corr = top_numeric.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=ax3)
    ax3.set_title('Feature Correlations')
    
    # 4. Feature distributions
    ax4 = axes[1, 1]
    key_features = ['fc_MPa', 'Axial_Load_Ratio', 'Aspect_Ratio', 'rho_l_fyl_fc']
    available = [f for f in key_features if f in df.columns]
    if available:
        df[available].hist(bins=30, ax=ax4, alpha=0.7)
    ax4.set_title('Key Feature Distributions')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nEDA plots saved to {save_path}")


# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """Create derived features."""
    df = df.copy()
    
    # Geometric features
    if 'Length_mm' in df.columns and 'Thickness_mm' in df.columns:
        df['Area_mm2'] = df['Length_mm'] * df['Thickness_mm']
    
    if 'Height_mm' in df.columns and 'Length_mm' in df.columns:
        df['H_L_ratio'] = df['Height_mm'] / df['Length_mm'].replace(0, np.nan)
    
    # Reinforcement indices (total reinforcement indicator)
    rho_cols = ['rho_l_pct', 'rho_t_pct', 'rho_sh_pct', 'rho_bl_pct']
    available_rho = [c for c in rho_cols if c in df.columns]
    if available_rho:
        df['Total_Rho'] = df[available_rho].sum(axis=1, skipna=True)
    
    # Normalized reinforcement ratios
    ratio_cols = ['rho_l_fyl_fc', 'rho_t_fyt_fc', 'rho_sh_fysh_fc', 'rho_bl_fybl_fc']
    available_ratios = [c for c in ratio_cols if c in df.columns]
    if available_ratios:
        df['Sum_Rho_Ratio'] = df[available_ratios].sum(axis=1, skipna=True)
    
    # Interaction terms
    if 'fc_MPa' in df.columns and 'Axial_Load_Ratio' in df.columns:
        df['fc_x_ALR'] = df['fc_MPa'] * df['Axial_Load_Ratio']
    
    if 'Aspect_Ratio' in df.columns and 'Shear_Span_Ratio' in df.columns:
        df['AR_x_SSR'] = df['Aspect_Ratio'] * df['Shear_Span_Ratio']
    
    print(f"\nEngineered {len(df.columns)} total features")
    return df


def engineer_advanced_features(df):
    """
    Advanced feature engineering for SCARCE DATA.
    Creates domain-specific, physics-based, and interaction features.
    """
    df = df.copy()
    n_original = len(df.columns)
    
    print("\n" + "="*70)
    print("ADVANCED FEATURE ENGINEERING FOR SCARCE DATA")
    print("="*70)
    
    # -------------------------------------------------------------------------
    # 1. PHYSICS-BASED FEATURES (Structural Engineering Domain Knowledge)
    # -------------------------------------------------------------------------
    print("\n[1] Physics-Based Features...")
    
    # Shear capacity indicators (ACI 318 inspired)
    if all(c in df.columns for c in ['fc_MPa', 'Thickness_mm', 'Length_mm']):
        # Concrete contribution to shear (simplified)
        df['Vc_proxy'] = np.sqrt(df['fc_MPa']) * df['Thickness_mm'] * df['Length_mm'] / 1000
    
    # Reinforcement contribution proxies
    if all(c in df.columns for c in ['rho_t_pct', 'fy_MPa', 'Thickness_mm', 'Length_mm']):
        df['Vs_proxy'] = df['rho_t_pct'] * df['fy_MPa'] * df['Thickness_mm'] * df['Length_mm'] / 100000
    
    # Flexural capacity proxy
    if all(c in df.columns for c in ['rho_l_pct', 'fyl_MPa', 'fc_MPa', 'Length_mm', 'Thickness_mm']):
        df['Mn_proxy'] = (df['rho_l_pct'] / 100) * df['fyl_MPa'] * df['Thickness_mm'] * (df['Length_mm']**2) / 1e6
    
    # Shear-flexure interaction
    if 'Vc_proxy' in df.columns and 'Mn_proxy' in df.columns:
        df['Shear_Flex_Ratio'] = df['Vc_proxy'] / (df['Mn_proxy'] + 1e-10)
    
    # Wall slenderness
    if all(c in df.columns for c in ['Height_mm', 'Thickness_mm']):
        df['Slenderness'] = df['Height_mm'] / df['Thickness_mm']
    
    # Confinement effectiveness
    if all(c in df.columns for c in ['rho_sh_pct', 'rho_bl_pct']):
        df['Confinement_Index'] = df['rho_sh_pct'] + 2 * df['rho_bl_pct']
    
    # Axial stress
    if all(c in df.columns for c in ['Axial_Load_Ratio', 'fc_MPa']):
        df['Axial_Stress'] = df['Axial_Load_Ratio'] * df['fc_MPa']
    
    # -------------------------------------------------------------------------
    # 2. GEOMETRIC FEATURES
    # -------------------------------------------------------------------------
    print("[2] Geometric Features...")
    
    if all(c in df.columns for c in ['Length_mm', 'Thickness_mm', 'Height_mm']):
        df['Volume_mm3'] = df['Length_mm'] * df['Thickness_mm'] * df['Height_mm']
        df['Surface_Area'] = 2 * (df['Length_mm'] * df['Thickness_mm'] + 
                                   df['Length_mm'] * df['Height_mm'] + 
                                   df['Thickness_mm'] * df['Height_mm'])
        df['Compactness'] = df['Volume_mm3'] / (df['Surface_Area'] + 1e-10)
    
    # Section modulus proxy
    if all(c in df.columns for c in ['Thickness_mm', 'Length_mm']):
        df['Section_Modulus'] = df['Thickness_mm'] * (df['Length_mm'] ** 2) / 6
        df['Moment_Inertia'] = df['Thickness_mm'] * (df['Length_mm'] ** 3) / 12
    
    # -------------------------------------------------------------------------
    # 3. REINFORCEMENT FEATURES
    # -------------------------------------------------------------------------
    print("[3] Reinforcement Features...")
    
    rho_cols = ['rho_l_pct', 'rho_t_pct', 'rho_sh_pct', 'rho_bl_pct']
    available_rho = [c for c in rho_cols if c in df.columns]
    
    if len(available_rho) >= 2:
        # Total reinforcement
        df['Total_Rho'] = df[available_rho].sum(axis=1)
        
        # Reinforcement ratios
        if 'rho_l_pct' in df.columns and 'rho_t_pct' in df.columns:
            df['Rho_L_T_Ratio'] = df['rho_l_pct'] / (df['rho_t_pct'] + 1e-10)
        
        # Reinforcement balance
        df['Rho_Std'] = df[available_rho].std(axis=1)
        df['Rho_Max'] = df[available_rho].max(axis=1)
        df['Rho_Min'] = df[available_rho].min(axis=1)
        df['Rho_Range'] = df['Rho_Max'] - df['Rho_Min']
    
    # Mechanical reinforcement ratio (omega)
    if all(c in df.columns for c in ['rho_l_pct', 'fyl_MPa', 'fc_MPa']):
        df['Omega_l'] = (df['rho_l_pct'] / 100) * df['fyl_MPa'] / df['fc_MPa']
    
    if all(c in df.columns for c in ['rho_t_pct', 'fy_MPa', 'fc_MPa']):
        df['Omega_t'] = (df['rho_t_pct'] / 100) * df['fy_MPa'] / df['fc_MPa']
    
    # -------------------------------------------------------------------------
    # 4. INTERACTION FEATURES
    # -------------------------------------------------------------------------
    print("[4] Interaction Features...")
    
    # Key interactions based on structural mechanics
    interactions = [
        ('fc_MPa', 'Axial_Load_Ratio'),
        ('fc_MPa', 'Aspect_Ratio'),
        ('fc_MPa', 'Shear_Span_Ratio'),
        ('Aspect_Ratio', 'Axial_Load_Ratio'),
        ('Shear_Span_Ratio', 'Axial_Load_Ratio'),
        ('Aspect_Ratio', 'Shear_Span_Ratio'),
        ('Total_Rho', 'fc_MPa') if 'Total_Rho' in df.columns else None,
        ('Slenderness', 'Axial_Load_Ratio') if 'Slenderness' in df.columns else None,
    ]
    
    for pair in interactions:
        if pair is None:
            continue
        col1, col2 = pair
        if col1 in df.columns and col2 in df.columns:
            # Multiplication
            df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
            # Division (both ways can be meaningful)
            df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-10)
    
    # -------------------------------------------------------------------------
    # 5. POLYNOMIAL FEATURES (selective)
    # -------------------------------------------------------------------------
    print("[5] Polynomial Features...")
    
    # Square terms for key features
    poly_cols = ['fc_MPa', 'Axial_Load_Ratio', 'Aspect_Ratio', 'Shear_Span_Ratio']
    for col in poly_cols:
        if col in df.columns:
            df[f'{col}_sq'] = df[col] ** 2
            df[f'{col}_sqrt'] = np.sqrt(np.abs(df[col]))
    
    # -------------------------------------------------------------------------
    # 6. RATIO FEATURES
    # -------------------------------------------------------------------------
    print("[6] Ratio Features...")
    
    # Normalized reinforcement indices
    ratio_cols = ['rho_l_fyl_fc', 'rho_t_fyt_fc', 'rho_sh_fysh_fc', 'rho_bl_fybl_fc']
    available_ratios = [c for c in ratio_cols if c in df.columns]
    
    if len(available_ratios) >= 2:
        df['Sum_Rho_Ratio'] = df[available_ratios].sum(axis=1)
        df['Mean_Rho_Ratio'] = df[available_ratios].mean(axis=1)
        df['Max_Rho_Ratio'] = df[available_ratios].max(axis=1)
    
    # -------------------------------------------------------------------------
    # 7. CATEGORICAL ENCODING FEATURES
    # -------------------------------------------------------------------------
    print("[7] Categorical Encoding...")
    
    # Failure type interactions
    if 'Failure_Type' in df.columns:
        for col in ['fc_MPa', 'Axial_Load_Ratio', 'Aspect_Ratio']:
            if col in df.columns:
                # Group statistics
                group_mean = df.groupby('Failure_Type')[col].transform('mean')
                df[f'{col}_by_Failure_mean'] = group_mean
                df[f'{col}_Failure_diff'] = df[col] - group_mean
    
    # Wall cross section interactions  
    if 'Walls_Cross_Section' in df.columns:
        for col in ['fc_MPa', 'Total_Rho']:
            if col in df.columns:
                group_mean = df.groupby('Walls_Cross_Section')[col].transform('mean')
                df[f'{col}_by_Section_mean'] = group_mean
    
    # -------------------------------------------------------------------------
    # 8. BINNED FEATURES (capture non-linearity)
    # -------------------------------------------------------------------------
    print("[8] Binned Features...")
    
    bin_cols = ['Axial_Load_Ratio', 'Aspect_Ratio', 'fc_MPa']
    for col in bin_cols:
        if col in df.columns:
            df[f'{col}_bin'] = pd.qcut(df[col], q=5, labels=False, duplicates='drop')
    
    n_new = len(df.columns) - n_original
    print(f"\n>> Created {n_new} new features (total: {len(df.columns)})")
    
    return df


def augment_data(X, y, method='noise', n_augment=1, noise_level=0.05):
    """
    Data augmentation for regression with scarce data.
    
    Methods:
    - 'noise': Add Gaussian noise to features
    - 'smogn': SMOGN-like oversampling for rare target values
    - 'mixup': Mixup augmentation (interpolate between samples)
    - 'bootstrap': Bootstrap resampling with noise
    """
    X_aug = X.copy()
    y_aug = y.copy()
    
    print(f"\n[Data Augmentation] Method: {method}, Original samples: {len(y)}")
    
    if method == 'noise':
        # Add Gaussian noise to features
        for _ in range(n_augment):
            noise = np.random.normal(0, noise_level, X.shape) * np.std(X, axis=0)
            X_noisy = X + noise
            X_aug = np.vstack([X_aug, X_noisy])
            y_aug = np.concatenate([y_aug, y])
    
    elif method == 'smogn':
        # Oversample rare target values (tails of distribution)
        # Identify rare samples (in tails)
        q_low, q_high = np.percentile(y, [10, 90])
        rare_mask = (y <= q_low) | (y >= q_high)
        X_rare = X[rare_mask]
        y_rare = y[rare_mask]
        
        for _ in range(n_augment * 2):  # More augmentation for rare samples
            if len(X_rare) > 1:
                # Interpolate between rare samples
                idx1, idx2 = np.random.choice(len(X_rare), 2, replace=False)
                alpha = np.random.uniform(0.3, 0.7)
                X_new = alpha * X_rare[idx1] + (1 - alpha) * X_rare[idx2]
                y_new = alpha * y_rare[idx1] + (1 - alpha) * y_rare[idx2]
                
                # Add small noise
                X_new += np.random.normal(0, noise_level * 0.5, X_new.shape) * np.std(X, axis=0)
                
                X_aug = np.vstack([X_aug, X_new.reshape(1, -1)])
                y_aug = np.append(y_aug, y_new)
    
    elif method == 'mixup':
        # Mixup: interpolate between random pairs
        for _ in range(n_augment * len(y) // 2):
            idx1, idx2 = np.random.choice(len(y), 2, replace=False)
            alpha = np.random.beta(0.4, 0.4)  # Beta distribution for mixup
            
            X_new = alpha * X[idx1] + (1 - alpha) * X[idx2]
            y_new = alpha * y[idx1] + (1 - alpha) * y[idx2]
            
            X_aug = np.vstack([X_aug, X_new.reshape(1, -1)])
            y_aug = np.append(y_aug, y_new)
    
    elif method == 'bootstrap':
        # Bootstrap with noise
        for _ in range(n_augment):
            # Sample with replacement
            idx = np.random.choice(len(y), len(y), replace=True)
            X_boot = X[idx]
            y_boot = y[idx]
            
            # Add noise
            noise = np.random.normal(0, noise_level, X_boot.shape) * np.std(X, axis=0)
            X_boot = X_boot + noise
            
            X_aug = np.vstack([X_aug, X_boot])
            y_aug = np.concatenate([y_aug, y_boot])
    
    print(f"  Augmented samples: {len(y_aug)} ({len(y_aug) - len(y)} new)")
    return X_aug, y_aug


def compare_augmentation_strategies(X, y):
    """Compare different data augmentation strategies."""
    
    methods = ['none', 'noise', 'smogn', 'mixup', 'bootstrap']
    results = {}
    
    print("\n" + "="*70)
    print("COMPARING DATA AUGMENTATION STRATEGIES")
    print("="*70)
    
    for method in methods:
        print(f"\nTesting {method}...")
        
        if method == 'none':
            X_use, y_use = X, y
        else:
            X_use, y_use = augment_data(X, y, method=method, n_augment=1, noise_level=0.03)
        
        # Use repeated K-fold for more robust estimate
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        
        # Repeated 5-fold CV
        scores = []
        for seed in range(3):  # 3 repetitions
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            fold_scores = cross_val_score(model, X_use, y_use, cv=kf, scoring='neg_mean_squared_error')
            scores.extend(fold_scores)
        
        rmse = np.sqrt(-np.mean(scores))
        rmse_std = np.sqrt(-np.array(scores)).std()
        
        results[method] = {'rmse': rmse, 'rmse_std': rmse_std}
        print(f"  CV RMSE: {rmse:.4f} (+/- {rmse_std:.4f})")
    
    best_method = min(results, key=lambda x: results[x]['rmse'])
    print(f"\n>> Best augmentation: {best_method}")
    return best_method, results


def small_data_cv(X, y, model, n_splits=5, n_repeats=5):
    """
    Cross-validation strategies optimized for small datasets.
    Uses Repeated K-Fold and optionally Leave-One-Out.
    """
    from sklearn.model_selection import RepeatedKFold, LeaveOneOut
    
    results = {}
    
    # Repeated K-Fold
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    scores = cross_val_score(model, X, y, cv=rkf, scoring='neg_mean_squared_error')
    results['repeated_kfold'] = {
        'rmse': np.sqrt(-scores.mean()),
        'rmse_std': np.sqrt(-scores).std()
    }
    
    # Leave-One-Out (only if dataset is small enough)
    if len(y) <= 200:
        loo = LeaveOneOut()
        scores = cross_val_score(model, X, y, cv=loo, scoring='neg_mean_squared_error')
        results['loo'] = {
            'rmse': np.sqrt(-scores.mean()),
            'rmse_std': np.sqrt(-scores).std()
        }
    
    return results


# ============================================================================
# 4. MISSING DATA IMPUTATION STRATEGIES
# ============================================================================

def impute_data(df, strategy='knn', n_neighbors=5):
    """
    Apply different imputation strategies.
    
    Strategies:
    - 'mean': Simple mean imputation
    - 'median': Simple median imputation
    - 'knn': K-Nearest Neighbors imputation
    - 'iterative': MICE (Multiple Imputation by Chained Equations)
    - 'rf': Random Forest based iterative imputation
    """
    df = df.copy()
    
    # Separate numeric and non-numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Store non-numeric data
    non_numeric_data = df[non_numeric_cols].copy() if non_numeric_cols else None
    
    # Work with numeric data
    X_numeric = df[numeric_cols].values
    
    if strategy == 'mean':
        imputer = SimpleImputer(strategy='mean')
    elif strategy == 'median':
        imputer = SimpleImputer(strategy='median')
    elif strategy == 'knn':
        imputer = KNNImputer(n_neighbors=n_neighbors, weights='distance')
    elif strategy == 'iterative':
        imputer = IterativeImputer(max_iter=20, random_state=42)
    elif strategy == 'rf':
        imputer = IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=-1),
            max_iter=10,
            random_state=42
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    X_imputed = imputer.fit_transform(X_numeric)
    
    # Reconstruct dataframe
    df_imputed = pd.DataFrame(X_imputed, columns=numeric_cols, index=df.index)
    
    # Add back non-numeric columns
    if non_numeric_data is not None:
        for col in non_numeric_cols:
            df_imputed[col] = non_numeric_data[col].values
    
    print(f"Imputed data using '{strategy}' strategy")
    print(f"  - Before: {df[numeric_cols].isnull().sum().sum()} missing values")
    print(f"  - After:  {df_imputed[numeric_cols].isnull().sum().sum()} missing values")
    
    return df_imputed


def compare_imputation_strategies(df, target_col='V_sqrt_fc'):
    """Compare different imputation strategies using cross-validation."""
    strategies = ['mean', 'median', 'knn', 'iterative']
    results = {}
    
    print("\n" + "="*70)
    print("COMPARING IMPUTATION STRATEGIES")
    print("="*70)
    
    for strategy in strategies:
        print(f"\nTesting {strategy} imputation...")
        try:
            df_imputed = impute_data(df.copy(), strategy=strategy)
            
            # Prepare features
            feature_cols = [c for c in df_imputed.select_dtypes(include=[np.number]).columns 
                          if c != target_col]
            X = df_imputed[feature_cols].values
            y = df_imputed[target_col].values
            
            # Quick cross-validation with RF
            model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
            scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
            rmse = np.sqrt(-scores.mean())
            
            results[strategy] = {
                'rmse': rmse,
                'rmse_std': np.sqrt(-scores).std()
            }
            print(f"  CV RMSE: {rmse:.4f} (+/- {results[strategy]['rmse_std']:.4f})")
        except Exception as e:
            print(f"  Failed: {e}")
            results[strategy] = {'rmse': np.inf, 'rmse_std': 0}
    
    best_strategy = min(results, key=lambda x: results[x]['rmse'])
    print(f"\n>> Best imputation strategy: {best_strategy}")
    return best_strategy, results


# ============================================================================
# 5. SKEWNESS & OUTLIER HANDLING
# ============================================================================

from scipy import stats
from scipy.stats import skew, boxcox, yeojohnson

def analyze_skewness(df, threshold=1.0):
    """Analyze skewness of numeric features."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    skewness = {}
    
    print("\n" + "="*70)
    print("SKEWNESS ANALYSIS")
    print("="*70)
    print(f"{'Feature':<25} {'Skewness':>10} {'Status':<15}")
    print("-"*50)
    
    for col in numeric_cols:
        data = df[col].dropna()
        if len(data) > 10:
            sk = skew(data)
            skewness[col] = sk
            status = "HIGHLY SKEWED" if abs(sk) > threshold else "OK"
            if abs(sk) > threshold:
                print(f"{col:<25} {sk:>10.3f} {status:<15}")
    
    skewed_features = [k for k, v in skewness.items() if abs(v) > threshold]
    print(f"\n>> {len(skewed_features)} highly skewed features (|skew| > {threshold})")
    return skewness, skewed_features


def transform_skewed_features(df, method='log', skewed_cols=None, threshold=1.0):
    """
    Transform skewed features using various methods.
    
    Methods:
    - 'log': Log transform (log1p for handling zeros)
    - 'sqrt': Square root transform
    - 'boxcox': Box-Cox transform (requires positive values)
    - 'yeojohnson': Yeo-Johnson transform (handles negative values)
    - 'reciprocal': 1/x transform
    - 'power': Power transform (x^0.5, x^0.25, etc.)
    """
    df = df.copy()
    
    # Auto-detect skewed columns if not provided
    if skewed_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        skewed_cols = []
        for col in numeric_cols:
            data = df[col].dropna()
            if len(data) > 10 and abs(skew(data)) > threshold:
                skewed_cols.append(col)
    
    transformed_cols = []
    transform_info = {}
    
    for col in skewed_cols:
        original_skew = skew(df[col].dropna())
        
        try:
            if method == 'log':
                # Log1p handles zeros: log(1 + x)
                min_val = df[col].min()
                if min_val <= 0:
                    shift = abs(min_val) + 1
                    df[col] = np.log1p(df[col] + shift)
                    transform_info[col] = {'method': 'log', 'shift': shift}
                else:
                    df[col] = np.log1p(df[col])
                    transform_info[col] = {'method': 'log', 'shift': 0}
                    
            elif method == 'sqrt':
                min_val = df[col].min()
                if min_val < 0:
                    shift = abs(min_val)
                    df[col] = np.sqrt(df[col] + shift)
                    transform_info[col] = {'method': 'sqrt', 'shift': shift}
                else:
                    df[col] = np.sqrt(df[col])
                    transform_info[col] = {'method': 'sqrt', 'shift': 0}
                    
            elif method == 'boxcox':
                min_val = df[col].min()
                if min_val <= 0:
                    shift = abs(min_val) + 1
                    data = df[col] + shift
                else:
                    shift = 0
                    data = df[col]
                
                # Only transform non-null values
                mask = ~data.isnull()
                transformed, lmbda = boxcox(data[mask].values)
                df.loc[mask, col] = transformed
                transform_info[col] = {'method': 'boxcox', 'lambda': lmbda, 'shift': shift}
                
            elif method == 'yeojohnson':
                mask = ~df[col].isnull()
                transformed, lmbda = yeojohnson(df.loc[mask, col].values)
                df.loc[mask, col] = transformed
                transform_info[col] = {'method': 'yeojohnson', 'lambda': lmbda}
                
            elif method == 'reciprocal':
                # Avoid division by zero
                df[col] = 1 / (df[col] + 1e-10)
                transform_info[col] = {'method': 'reciprocal'}
                
            elif method == 'power':
                # x^0.25 - good for heavily right-skewed data
                min_val = df[col].min()
                if min_val < 0:
                    shift = abs(min_val)
                    df[col] = np.power(df[col] + shift, 0.25)
                else:
                    df[col] = np.power(df[col], 0.25)
                transform_info[col] = {'method': 'power', 'exponent': 0.25}
            
            new_skew = skew(df[col].dropna())
            transformed_cols.append(col)
            
        except Exception as e:
            print(f"  Warning: Could not transform {col}: {e}")
            continue
    
    print(f"\nTransformed {len(transformed_cols)} features using '{method}' method")
    return df, transform_info


def handle_outliers(df, method='clip', threshold=3.0, cols=None):
    """
    Handle outliers using various methods.
    
    Methods:
    - 'clip': Clip values to threshold * std from mean
    - 'iqr': Clip using IQR method (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
    - 'winsorize': Replace extreme values with percentile values
    - 'zscore_remove': Remove rows with z-score > threshold
    - 'log_clip': Log transform then clip
    - 'robust_zscore': Use median and MAD instead of mean/std
    """
    df = df.copy()
    
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_info = {}
    
    for col in cols:
        data = df[col].dropna()
        if len(data) < 10:
            continue
            
        original_min, original_max = data.min(), data.max()
        n_outliers = 0
        
        if method == 'clip':
            mean, std = data.mean(), data.std()
            lower = mean - threshold * std
            upper = mean + threshold * std
            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower, upper)
            
        elif method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower, upper)
            
        elif method == 'winsorize':
            lower_pct = data.quantile(0.01)
            upper_pct = data.quantile(0.99)
            n_outliers = ((df[col] < lower_pct) | (df[col] > upper_pct)).sum()
            df[col] = df[col].clip(lower_pct, upper_pct)
            
        elif method == 'zscore_remove':
            z_scores = np.abs(stats.zscore(data))
            mask = z_scores < threshold
            n_outliers = (~mask).sum()
            # Don't remove rows here, just mark
            outlier_info[col] = {'method': method, 'n_outliers': n_outliers}
            continue
            
        elif method == 'robust_zscore':
            # Use median and MAD (Median Absolute Deviation)
            median = data.median()
            mad = np.median(np.abs(data - median))
            if mad == 0:
                mad = 1e-10
            modified_z = 0.6745 * (df[col] - median) / mad
            lower = median - threshold * mad / 0.6745
            upper = median + threshold * mad / 0.6745
            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower, upper)
            
        elif method == 'log_clip':
            # Log transform, clip, then inverse
            min_val = data.min()
            shift = abs(min_val) + 1 if min_val <= 0 else 0
            log_data = np.log1p(data + shift)
            mean, std = log_data.mean(), log_data.std()
            lower = mean - threshold * std
            upper = mean + threshold * std
            log_col = np.log1p(df[col] + shift)
            n_outliers = ((log_col < lower) | (log_col > upper)).sum()
            log_col = log_col.clip(lower, upper)
            df[col] = np.expm1(log_col) - shift
        
        if n_outliers > 0:
            outlier_info[col] = {
                'method': method, 
                'n_outliers': n_outliers,
                'original_range': (original_min, original_max),
                'new_range': (df[col].min(), df[col].max())
            }
    
    total_outliers = sum(info.get('n_outliers', 0) for info in outlier_info.values())
    print(f"\nHandled outliers using '{method}' method")
    print(f"  - Total outliers treated: {total_outliers}")
    return df, outlier_info


def compare_transformations(df, target_col='V_sqrt_fc'):
    """Compare different transformation strategies."""
    
    transform_methods = ['log', 'sqrt', 'boxcox', 'yeojohnson']
    outlier_methods = ['clip', 'iqr', 'winsorize', 'robust_zscore']
    
    results = []
    
    print("\n" + "="*70)
    print("COMPARING TRANSFORMATION STRATEGIES")
    print("="*70)
    
    # Get skewed columns (excluding target)
    _, skewed_cols = analyze_skewness(df)
    skewed_cols = [c for c in skewed_cols if c != target_col]
    
    # Baseline (no transformation)
    print("\n--- Baseline (no transformation) ---")
    df_baseline = df.copy()
    feature_cols = [c for c in df_baseline.select_dtypes(include=[np.number]).columns 
                   if c != target_col]
    X = df_baseline[feature_cols].values
    y = df_baseline[target_col].values
    
    # Handle any remaining NaNs
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)
    
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
    baseline_rmse = np.sqrt(-scores.mean())
    print(f"  CV RMSE: {baseline_rmse:.4f}")
    results.append({'method': 'baseline', 'rmse': baseline_rmse})
    
    # Test transform methods
    print("\n--- Transformation Methods ---")
    for method in transform_methods:
        try:
            df_transformed, _ = transform_skewed_features(df.copy(), method=method, skewed_cols=skewed_cols)
            
            feature_cols = [c for c in df_transformed.select_dtypes(include=[np.number]).columns 
                          if c != target_col]
            X = df_transformed[feature_cols].values
            y = df_transformed[target_col].values
            
            X = imputer.fit_transform(X)
            
            scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
            rmse = np.sqrt(-scores.mean())
            print(f"  {method:<15} CV RMSE: {rmse:.4f}")
            results.append({'method': f'transform_{method}', 'rmse': rmse})
        except Exception as e:
            print(f"  {method:<15} Failed: {e}")
    
    # Test outlier methods
    print("\n--- Outlier Handling Methods ---")
    for method in outlier_methods:
        try:
            df_cleaned, _ = handle_outliers(df.copy(), method=method)
            
            feature_cols = [c for c in df_cleaned.select_dtypes(include=[np.number]).columns 
                          if c != target_col]
            X = df_cleaned[feature_cols].values
            y = df_cleaned[target_col].values
            
            X = imputer.fit_transform(X)
            
            scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
            rmse = np.sqrt(-scores.mean())
            print(f"  {method:<15} CV RMSE: {rmse:.4f}")
            results.append({'method': f'outlier_{method}', 'rmse': rmse})
        except Exception as e:
            print(f"  {method:<15} Failed: {e}")
    
    # Combined: best transform + best outlier handling
    print("\n--- Combined (transform + outlier) ---")
    try:
        df_combined, _ = transform_skewed_features(df.copy(), method='yeojohnson', skewed_cols=skewed_cols)
        df_combined, _ = handle_outliers(df_combined, method='iqr')
        
        feature_cols = [c for c in df_combined.select_dtypes(include=[np.number]).columns 
                      if c != target_col]
        X = df_combined[feature_cols].values
        y = df_combined[target_col].values
        
        X = imputer.fit_transform(X)
        
        scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
        rmse = np.sqrt(-scores.mean())
        print(f"  yeojohnson+iqr  CV RMSE: {rmse:.4f}")
        results.append({'method': 'combined_yeo_iqr', 'rmse': rmse})
    except Exception as e:
        print(f"  Combined Failed: {e}")
    
    # Find best
    results_df = pd.DataFrame(results)
    best = results_df.loc[results_df['rmse'].idxmin()]
    print(f"\n>> Best strategy: {best['method']} (RMSE: {best['rmse']:.4f})")
    
    return results_df


def plot_distributions(df, cols=None, save_path='distributions.png'):
    """Plot before/after distribution comparisons."""
    if cols is None:
        # Get most skewed columns
        skewness, skewed_cols = analyze_skewness(df, threshold=0.5)
        cols = skewed_cols[:8]  # Top 8
    
    n_cols = len(cols)
    if n_cols == 0:
        return
    
    fig, axes = plt.subplots(n_cols, 3, figsize=(12, 3*n_cols))
    if n_cols == 1:
        axes = axes.reshape(1, -1)
    
    for i, col in enumerate(cols):
        data = df[col].dropna()
        
        # Original
        axes[i, 0].hist(data, bins=30, edgecolor='black', alpha=0.7)
        axes[i, 0].set_title(f'{col}\nOriginal (skew={skew(data):.2f})')
        
        # Log transform
        min_val = data.min()
        shift = abs(min_val) + 1 if min_val <= 0 else 0
        log_data = np.log1p(data + shift)
        axes[i, 1].hist(log_data, bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[i, 1].set_title(f'Log Transform (skew={skew(log_data):.2f})')
        
        # Yeo-Johnson
        yj_data, _ = yeojohnson(data)
        axes[i, 2].hist(yj_data, bins=30, edgecolor='black', alpha=0.7, color='orange')
        axes[i, 2].set_title(f'Yeo-Johnson (skew={skew(yj_data):.2f})')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nDistribution plots saved to {save_path}")


# ============================================================================
# 6. NORMALIZATION STRATEGIES
# ============================================================================

def normalize_data(X, method='standard'):
    """
    Apply different normalization methods.
    
    Methods:
    - 'standard': StandardScaler (z-score normalization)
    - 'minmax': MinMaxScaler (0-1 scaling)
    - 'robust': RobustScaler (median and IQR based)
    - 'quantile': QuantileTransformer (uniform/gaussian output)
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    elif method == 'quantile':
        scaler = QuantileTransformer(output_distribution='normal', random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def compare_normalization_methods(X, y, random_state: int = 42):
    """Compare normalization methods."""
    methods = ['standard', 'minmax', 'robust', 'quantile']
    results = {}
    
    print("\n" + "="*70)
    print("COMPARING NORMALIZATION METHODS")
    print("="*70)
    
    for method in methods:
        X_scaled, _ = normalize_data(X, method=method)
        
        model = RandomForestRegressor(n_estimators=50, random_state=random_state, n_jobs=-1)
        scores = cross_val_score(model, X_scaled, y, cv=5, scoring='neg_mean_squared_error')
        rmse = np.sqrt(-scores.mean())
        
        results[method] = rmse
        print(f"{method:12s} CV RMSE: {rmse:.4f}")
    
    best_method = min(results, key=results.get)
    print(f"\n>> Best normalization: {best_method}")
    return best_method, results


# ============================================================================
# 6. BASELINE MODELS: XGBoost & Random Forest
# ============================================================================

def train_random_forest(X_train, X_test, y_train, y_test, **kwargs):
    """Train and evaluate Random Forest."""
    default_params = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': -1
    }
    default_params.update(kwargs)
    
    model = RandomForestRegressor(**default_params)
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test)
    }
    
    return model, metrics, y_pred_test


def train_xgboost(X_train, X_test, y_train, y_test, **kwargs):
    """Train and evaluate XGBoost."""
    default_params = {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_jobs': -1
    }
    default_params.update(kwargs)
    
    model = XGBRegressor(**default_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test)
    }
    
    return model, metrics, y_pred_test


# ============================================================================
# 7. NEURAL ADDITIVE MODEL (NAM)
# ============================================================================

def train_nam(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_names,
    hidden_units=[32, 16],
    epochs=100,
    lr=0.001,
    batch_size=32,
    random_state: int = 42,
):
    """
    Train Neural Additive Model (NAM) - Simplified sklearn version.
    
    NAM: y = bias + sum_i f_i(x_i)
    where f_i is a small neural network for feature i.
    
    This version uses sklearn MLPRegressor for compatibility.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.linear_model import Ridge
    
    n_features = X_train.shape[1]
    feature_models = []
    feature_contributions_train = np.zeros((X_train.shape[0], n_features))
    feature_contributions_test = np.zeros((X_test.shape[0], n_features))
    
    print(f"\nTraining NAM with {n_features} feature networks...")
    print("(This may take 5-15 minutes depending on feature count)")
    
    # Train individual feature networks
    for i in range(n_features):
        X_train_i = X_train[:, i:i+1]
        X_test_i = X_test[:, i:i+1]
        
        # Small MLP for each feature
        mlp = MLPRegressor(
            hidden_layer_sizes=(16, 8),
            activation='relu',
            solver='adam',
            alpha=0.01,
            max_iter=100,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10
        )
        
        mlp.fit(X_train_i, y_train)
        
        feature_contributions_train[:, i] = mlp.predict(X_train_i)
        feature_contributions_test[:, i] = mlp.predict(X_test_i)
        feature_models.append(mlp)
        
        if (i + 1) % 10 == 0:
            print(f"  Trained {i+1}/{n_features} feature networks...")
    
    print(f"  Trained {n_features}/{n_features} feature networks... Done!")
    
    # Combine contributions with Ridge regression
    combiner = Ridge(alpha=1.0)
    combiner.fit(feature_contributions_train, y_train)
    
    y_pred_train = combiner.predict(feature_contributions_train)
    y_pred_test = combiner.predict(feature_contributions_test)
    
    # Scale contributions by combiner weights
    contributions = []
    for i in range(n_features):
        contrib = feature_contributions_test[:, i:i+1] * combiner.coef_[i]
        contributions.append(contrib)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test)
    }
    
    class SklearnNAM:
        def __init__(self, feature_models, combiner):
            self.feature_models = feature_models
            self.combiner = combiner
        
        def predict(self, X):
            contribs = np.zeros((X.shape[0], len(self.feature_models)))
            for i, model in enumerate(self.feature_models):
                contribs[:, i] = model.predict(X[:, i:i+1])
            return self.combiner.predict(contribs)
    
    model = SklearnNAM(feature_models, combiner)
    train_losses = [metrics['train_rmse']]
    val_losses = [metrics['test_rmse']]
    
    return model, metrics, y_pred_test, contributions, (train_losses, val_losses)


# ============================================================================
# 8. EXPLAINABLE BOOSTING MACHINE (EBM)
# ============================================================================

def train_ebm(X_train, X_test, y_train, y_test, feature_names, random_state: int = 42):
    """
    Train Explainable Boosting Machine (EBM).
    
    EBM is a glass-box model that captures:
    - Main effects: y = Σ fᵢ(xᵢ)  
    - Pairwise interactions: + Σ fᵢⱼ(xᵢ, xⱼ)
    
    Best of both worlds: interpretable + captures interactions.
    """
    from interpret.glassbox import ExplainableBoostingRegressor
    
    print("\nTraining Explainable Boosting Machine (EBM)...")
    print("  (captures main effects + pairwise interactions)")
    
    # EBM with tuned parameters for this dataset size
    ebm = ExplainableBoostingRegressor(
        feature_names=feature_names,
        max_bins=256,              # Granularity of feature binning
        max_interaction_bins=32,   # Bins for interaction terms
        interactions=15,           # Number of automatic interaction pairs
        learning_rate=0.01,
        min_samples_leaf=3,        # Prevent overfitting on small data
        max_leaves=3,              # Shallow trees = less overfit
        n_jobs=-1,
        random_state=random_state
    )
    
    ebm.fit(X_train, y_train)
    
    y_pred_train = ebm.predict(X_train)
    y_pred_test = ebm.predict(X_test)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test)
    }
    
    # Get feature importances
    importances = ebm.term_importances()
    term_names = ebm.term_names_
    
    print(f"\n  Top 10 important terms (features + interactions):")
    importance_order = np.argsort(importances)[::-1]
    for i in range(min(10, len(importance_order))):
        idx = importance_order[i]
        print(f"    {i+1}. {term_names[idx]}: {importances[idx]:.4f}")
    
    return ebm, metrics, y_pred_test


def plot_ebm_interpretability(ebm, feature_names, save_path='ebm_interpretability.png'):
    """Plot EBM feature shape functions and interactions."""
    from interpret import show
    
    # Get global explanation
    ebm_global = ebm.explain_global()
    
    # Get term importances
    importances = ebm.term_importances()
    term_names = ebm.term_names_
    
    # Sort by importance
    importance_order = np.argsort(importances)[::-1]
    
    # Plot top 12 terms (mix of main effects and interactions)
    n_plots = min(12, len(term_names))
    n_cols = 3
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()
    
    for i in range(n_plots):
        idx = importance_order[i]
        term_name = term_names[idx]
        
        # Get the shape function data
        data = ebm_global.data(idx)
        
        ax = axes[i]
        
        if ' x ' in term_name:
            # Interaction term - show as text summary
            ax.text(0.5, 0.5, f"Interaction:\n{term_name}\n\nImportance: {importances[idx]:.4f}", 
                   ha='center', va='center', fontsize=10, transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
        else:
            # Main effect - plot shape function
            if 'names' in data and 'scores' in data:
                x_vals = np.atleast_1d(data['names'])
                y_vals = np.atleast_1d(data['scores'])
                # EBM can return names/scores with off-by-one length; align to same size
                n = min(len(x_vals), len(y_vals))
                if n == 0:
                    ax.text(0.5, 0.5, f'No data\n{term_name}', ha='center', va='center', transform=ax.transAxes)
                else:
                    x_vals, y_vals = x_vals[:n], y_vals[:n]
                    ax.plot(range(n), y_vals, 'b-', linewidth=2)
                    ax.fill_between(range(n), y_vals, alpha=0.3)
                    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    if n > 10:
                        tick_idx = np.linspace(0, n - 1, 5, dtype=int)
                        ax.set_xticks(tick_idx)
                        ax.set_xticklabels([f'{x_vals[j]:.1f}' if isinstance(x_vals[j], (int, float)) else str(x_vals[j])[:8] for j in tick_idx], fontsize=7, rotation=45)
                    
        ax.set_title(f'{term_name}\n(imp: {importances[idx]:.3f})', fontsize=9)
        ax.tick_params(axis='both', labelsize=7)
    
    # Hide unused axes
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('EBM Shape Functions (Main Effects & Interactions)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nEBM interpretability plots saved to {save_path}")


def plot_nam_interpretability(X_test, contributions, feature_names, save_path='nam_interpretability.png'):
    """Plot NAM feature shape functions."""
    n_features = len(feature_names)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows))
    axes = axes.flatten()
    
    for i, (ax, name) in enumerate(zip(axes, feature_names)):
        if i < len(contributions):
            x_vals = X_test[:, i]
            y_vals = contributions[i].flatten()
            
            # Sort by x for plotting
            idx = np.argsort(x_vals)
            ax.scatter(x_vals[idx], y_vals[idx], alpha=0.3, s=10)
            ax.set_xlabel(name, fontsize=8)
            ax.set_ylabel('f(x)', fontsize=8)
            ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
            ax.tick_params(axis='both', labelsize=7)
    
    # Hide unused axes
    for i in range(len(feature_names), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('NAM Feature Shape Functions', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nNAM interpretability plots saved to {save_path}")


# ============================================================================
# 8. MODEL COMPARISON & VISUALIZATION
# ============================================================================

def compare_models(y_test, predictions_dict, save_path='model_comparison.png'):
    """Compare model predictions."""
    fig, axes = plt.subplots(1, len(predictions_dict), figsize=(5*len(predictions_dict), 5))
    if len(predictions_dict) == 1:
        axes = [axes]
    
    for ax, (name, y_pred) in zip(axes, predictions_dict.items()):
        ax.scatter(y_test, y_pred, alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        ax.set_xlabel('Actual V/sqrt(fc)')
        ax.set_ylabel('Predicted V/sqrt(fc)')
        ax.set_title(f'{name}\nRMSE={rmse:.3f}, R²={r2:.3f}')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nModel comparison plots saved to {save_path}")


def plot_feature_importance(model, feature_names, model_name, save_path='feature_importance.png'):
    """Plot feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]  # Top 20
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title(f'{model_name} - Top 20 Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nFeature importance plot saved to {save_path}")


def print_feature_importance_summary(rf_model, xgb_model, contributions, feature_names, ebm_model=None, top_k=15):
    """Print and save top-k important features for RF, XGBoost, NAM, and EBM."""
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE BY MODEL (top-%d)" % top_k)
    print("="*70)
    
    n = len(feature_names)
    
    # Random Forest
    imp = rf_model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_k]
    rf_top = [feature_names[i] for i in idx]
    print("\n  Random Forest:")
    for i, name in enumerate(rf_top, 1):
        print("    %2d. %s (%.4f)" % (i, name, imp[idx[i-1]]))
    
    # XGBoost
    imp = xgb_model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_k]
    xgb_top = [feature_names[i] for i in idx]
    print("\n  XGBoost:")
    for i, name in enumerate(xgb_top, 1):
        print("    %2d. %s (%.4f)" % (i, name, imp[idx[i-1]]))
    
    # NAM: mean absolute contribution (scaled by combiner weight is already in contributions)
    nam_imp = np.array([np.abs(contrib).mean() for contrib in contributions])
    idx = np.argsort(nam_imp)[::-1][:top_k]
    nam_top = [feature_names[i] for i in idx]
    print("\n  NAM (mean |contribution|):")
    for i, name in enumerate(nam_top, 1):
        print("    %2d. %s (%.4f)" % (i, name, nam_imp[idx[i-1]]))
    
    # EBM: term importances (main-effect terms only for direct feature comparison)
    if ebm_model is not None and hasattr(ebm_model, 'term_importances'):
        term_imp = ebm_model.term_importances()
        term_names = ebm_model.term_names_
        # Main-effect terms only (no " x ")
        main_effects = [(name.strip(), term_imp[i]) for i, name in enumerate(term_names) if ' x ' not in name and name.strip() in feature_names]
        main_effects.sort(key=lambda x: -x[1])
        ebm_top = [name for name, _ in main_effects[:top_k]]
        print("\n  EBM (main-effect terms):")
        for i, (name, val) in enumerate(main_effects[:top_k], 1):
            print("    %2d. %s (%.4f)" % (i, name, val))
    else:
        ebm_top = []
    
    # Save to CSV (one row per model, columns = rank 1..top_k)
    max_len = max(len(rf_top), len(xgb_top), len(nam_top), len(ebm_top) if ebm_top else 0)
    rows = []
    for label, top in [('Random Forest', rf_top), ('XGBoost', xgb_top), ('NAM', nam_top), ('EBM', ebm_top)]:
        row = {'Model': label}
        for r in range(max_len):
            row['Rank_%d' % (r+1)] = top[r] if r < len(top) else ''
        rows.append(row)
    pd.DataFrame(rows).to_csv('feature_importance_by_model.csv', index=False)
    print("\n  Saved to feature_importance_by_model.csv")


def plot_training_curves(train_losses, val_losses, save_path='nam_training.png'):
    """Plot NAM training curves."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss', alpha=0.8)
    plt.plot(val_losses, label='Validation Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('NAM Training Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# 9. MAIN PIPELINE
# ============================================================================

def main(filepath, seed: int = 42):
    """Run the complete pipeline."""
    print("="*70)
    print("STRUCTURAL WALL DATA ENGINEERING & ML PIPELINE")
    print("="*70)

    set_global_seed(seed)
    
    # 1. Load and clean data
    print("\n[1] Loading and cleaning data...")
    df = load_and_clean_data(filepath)
    
    # 2. EDA
    print("\n[2] Exploratory Data Analysis...")
    missing_pct = eda_report(df)
    plot_eda(df, save_path='eda_plots.png')
    
    # 3. Feature engineering
    print("\n[3] Basic Feature Engineering...")
    df = engineer_features(df)
    
    # 3b. Advanced feature engineering for scarce data
    print("\n[3b] Advanced Feature Engineering (Physics-based, Interactions, Polynomials)...")
    df = engineer_advanced_features(df)
    
    # 4. Compare imputation strategies
    print("\n[4] Comparing Imputation Strategies...")
    best_impute, impute_results = compare_imputation_strategies(df)
    
    # 5. Apply best imputation
    print("\n[5] Applying Best Imputation...")
    df_imputed = impute_data(df, strategy=best_impute)
    
    # 5b. Analyze and handle skewed features
    print("\n[5b] Analyzing Feature Distributions...")
    skewness, skewed_cols = analyze_skewness(df_imputed)
    skewed_cols = [c for c in skewed_cols if c != 'V_sqrt_fc']
    
    # Compare transformation strategies
    print("\n[5c] Comparing Transformation Strategies...")
    transform_results = compare_transformations(df_imputed)
    
    # Apply best transformations (Yeo-Johnson handles negatives well)
    print("\n[5d] Applying Transformations...")
    df_imputed, transform_info = transform_skewed_features(df_imputed, method='yeojohnson', skewed_cols=skewed_cols)
    
    # Handle outliers
    print("\n[5e] Handling Outliers...")
    df_imputed, outlier_info = handle_outliers(df_imputed, method='iqr')
    
    # Plot distributions
    plot_distributions(df_imputed, cols=skewed_cols[:8], save_path='distributions.png')
    
    # 6. Prepare features and target
    target_col = 'V_sqrt_fc'
    feature_cols = [c for c in df_imputed.select_dtypes(include=[np.number]).columns 
                   if c != target_col and c != 'Max_Shear_Force_kN']
    
    X = df_imputed[feature_cols].values
    y = df_imputed[target_col].values
    feature_names = feature_cols
    
    print(f"\nFeatures: {len(feature_names)}")
    print(f"Samples: {len(y)}")
    
    # 7. Compare normalization methods
    print("\n[6] Comparing Normalization Methods...")
    best_norm, norm_results = compare_normalization_methods(X, y, random_state=seed)
    
    # 8. Apply normalization and split
    print("\n[7] Preparing final dataset...")
    X_scaled, scaler = normalize_data(X, method=best_norm)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=seed
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # 8. Compare and apply data augmentation
    print("\n[8] Comparing Data Augmentation Strategies...")
    best_aug, aug_results = compare_augmentation_strategies(X_train, y_train)
    
    # Apply best augmentation to training data
    if best_aug != 'none':
        print(f"\n[8b] Applying {best_aug} augmentation...")
        X_train_aug, y_train_aug = augment_data(X_train, y_train, method=best_aug, n_augment=1, noise_level=0.03)
    else:
        X_train_aug, y_train_aug = X_train, y_train
    
    # 9. Train baseline models
    print("\n" + "="*70)
    print("[8] TRAINING BASELINE MODELS")
    print("="*70)
    
    print("\n--- Random Forest ---")
    rf_model, rf_metrics, rf_pred = train_random_forest(
        X_train_aug, X_test, y_train_aug, y_test, random_state=seed
    )
    print(f"Train RMSE: {rf_metrics['train_rmse']:.4f}, Test RMSE: {rf_metrics['test_rmse']:.4f}")
    print(f"Train R²: {rf_metrics['train_r2']:.4f}, Test R²: {rf_metrics['test_r2']:.4f}")
    
    print("\n--- XGBoost ---")
    xgb_model, xgb_metrics, xgb_pred = train_xgboost(
        X_train_aug, X_test, y_train_aug, y_test, random_state=seed
    )
    print(f"Train RMSE: {xgb_metrics['train_rmse']:.4f}, Test RMSE: {xgb_metrics['test_rmse']:.4f}")
    print(f"Train R²: {xgb_metrics['train_r2']:.4f}, Test R²: {xgb_metrics['test_r2']:.4f}")
    
    # 10. Train NAM
    print("\n" + "="*70)
    print("[9] TRAINING NEURAL ADDITIVE MODEL (NAM)")
    print("="*70)
    
    nam_model, nam_metrics, nam_pred, contributions, (train_losses, val_losses) = train_nam(
        X_train_aug, X_test, y_train_aug, y_test, feature_names,
        hidden_units=[16, 8], epochs=150, lr=0.002, batch_size=32, random_state=seed
    )
    print(f"\nTrain RMSE: {nam_metrics['train_rmse']:.4f}, Test RMSE: {nam_metrics['test_rmse']:.4f}")
    print(f"Train R²: {nam_metrics['train_r2']:.4f}, Test R²: {nam_metrics['test_r2']:.4f}")
    
    # 11. Train EBM (Explainable Boosting Machine)
    print("\n" + "="*70)
    print("[10] TRAINING EXPLAINABLE BOOSTING MACHINE (EBM)")
    print("="*70)
    
    try:
        ebm_model, ebm_metrics, ebm_pred = train_ebm(
            X_train_aug, X_test, y_train_aug, y_test, feature_names, random_state=seed
        )
        print(f"\nTrain RMSE: {ebm_metrics['train_rmse']:.4f}, Test RMSE: {ebm_metrics['test_rmse']:.4f}")
        print(f"Train R²: {ebm_metrics['train_r2']:.4f}, Test R²: {ebm_metrics['test_r2']:.4f}")
        ebm_available = True
    except ImportError:
        print("\n  interpretml not installed. Run: pip install interpret")
        print("  Skipping EBM...")
        ebm_available = False
        ebm_metrics = {'train_rmse': np.nan, 'test_rmse': np.nan, 'train_r2': np.nan, 'test_r2': np.nan, 'train_mae': np.nan, 'test_mae': np.nan}
        ebm_pred = np.zeros_like(y_test)
    
    # 11. Visualizations
    print("\n[10] Generating Visualizations...")
    
    # Model comparison
    predictions = {
        'Random Forest': rf_pred,
        'XGBoost': xgb_pred,
        'NAM': nam_pred
    }
    if ebm_available:
        predictions['EBM'] = ebm_pred
    compare_models(y_test, predictions, save_path='model_comparison.png')
    
    # Feature importance
    plot_feature_importance(rf_model, feature_names, 'Random Forest', 'rf_importance.png')
    plot_feature_importance(xgb_model, feature_names, 'XGBoost', 'xgb_importance.png')
    
    # NAM interpretability
    plot_nam_interpretability(X_test, contributions, feature_names, 'nam_interpretability.png')
    plot_training_curves(train_losses, val_losses, 'nam_training.png')
    
    # EBM interpretability
    if ebm_available:
        try:
            plot_ebm_interpretability(ebm_model, feature_names, 'ebm_interpretability.png')
        except Exception as e:
            print(f"  Could not generate EBM plots: {e}")
    
    # Feature importance summary (all models)
    print_feature_importance_summary(
        rf_model, xgb_model, contributions, feature_names,
        ebm_model=ebm_model if ebm_available else None,
        top_k=15
    )
    
    # 12. Summary
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    
    models_list = ['Random Forest', 'XGBoost', 'NAM']
    metrics_list = [rf_metrics, xgb_metrics, nam_metrics]
    
    if ebm_available:
        models_list.append('EBM')
        metrics_list.append(ebm_metrics)
    
    results_df = pd.DataFrame({
        'Model': models_list,
        'Train_RMSE': [m['train_rmse'] for m in metrics_list],
        'Test_RMSE': [m['test_rmse'] for m in metrics_list],
        'Train_R2': [m['train_r2'] for m in metrics_list],
        'Test_R2': [m['test_r2'] for m in metrics_list],
        'Train_MAE': [m['train_mae'] for m in metrics_list],
        'Test_MAE': [m['test_mae'] for m in metrics_list],
    })
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv('model_results.csv', index=False)
    print("\nResults saved to model_results.csv")
    
    return {
        'df': df_imputed,
        'feature_names': feature_names,
        'scaler': scaler,
        'models': {'rf': rf_model, 'xgb': xgb_model, 'nam': nam_model},
        'metrics': {'rf': rf_metrics, 'xgb': xgb_metrics, 'nam': nam_metrics},
        'imputation_strategy': best_impute,
        'normalization_method': best_norm
    }


if __name__ == "__main__":
    import argparse

    _dir = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.join(_dir, "Database_Negar.xlsx")

    parser = argparse.ArgumentParser(description="Structural wall ML pipeline")
    parser.add_argument(
        "--data",
        type=str,
        default=default_data,
        help="Path to Database_Negar.xlsx (default: next to this script)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(
            f"Could not find data file at '{args.data}'. "
            f"Place 'Database_Negar.xlsx' next to working_version.py, "
            f"or pass --data /full/path/to/Database_Negar.xlsx"
        )

    results = main(args.data, seed=args.seed)