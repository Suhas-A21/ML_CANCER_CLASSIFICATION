"""
Step 3 (Simplified): Train Lasso Classifiers

Fast version using L1 regularization (Lasso) only for speed.
Focus on demonstrating the deconfounding principle rather than hyperparameter tuning.

For each outer CV fold:
  - Branch A: Train Lasso on all ~13,756 genes
  - Branch B: Train Lasso on filtered genes (organ genes removed)
  - Use simple train/test split (no inner CV for speed)
  - Predict and evaluate on held-out fold

Output:
  - cv_results_fast.csv: AUC, sensitivity, specificity for each fold/branch
"""

import os
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, confusion_matrix
    from scipy.stats import rankdata
except ImportError:
    print("Installing scikit-learn...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "scipy"])
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, confusion_matrix
    from scipy.stats import rankdata

OUT_DIR = r"D:\ML_PROJECT\data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

# Load data
print("[OK] Loading data...")
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
meta = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)

with open(os.path.join(OUT_DIR, "cv_splits.pkl"), "rb") as f:
    cv_splits = pickle.load(f)

print(f"[OK] Loaded expression matrix: {X_all.shape}")
print(f"[OK] Loaded {len(cv_splits)} CV folds\n")


# ============================================================================
# Utility Functions
# ============================================================================

def rank_normalize(X):
    """Within-sample [0,1] rank normalization."""
    if isinstance(X, pd.DataFrame):
        X = X.values
    
    X_ranked = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        ranks = rankdata(X[i, :])
        X_ranked[i, :] = (ranks - 1.0) / (len(ranks) - 1.0)
    return X_ranked


# ============================================================================
# Process CV Folds
# ============================================================================

cv_results_list = []

for fold_key in sorted(cv_splits.keys()):
    fold_id = cv_splits[fold_key]["fold_id"]
    
    print(f"{'='*70}")
    print(f"FOLD {fold_id}: {cv_splits[fold_key]['test_cohorts']}")
    print(f"{'='*70}")
    
    # Get train/test indices and labels
    train_idx_all = cv_splits[fold_key]["train_idx"]
    test_idx_all = cv_splits[fold_key]["test_idx"]
    
    train_meta = meta.loc[train_idx_all]
    test_meta = meta.loc[test_idx_all]
    
    # Filter to tumor samples only (label 0 or 1, not -1 for normals)
    train_tumor_idx = train_meta[train_meta["label"].isin([0, 1])].index.tolist()
    test_tumor_idx = test_meta[test_meta["label"].isin([0, 1])].index.tolist()
    
    X_train = X_all.loc[train_tumor_idx].values
    X_test = X_all.loc[test_tumor_idx].values
    y_train = meta.loc[train_tumor_idx, "label"].values
    y_test = meta.loc[test_tumor_idx, "label"].values
    
    genes = X_all.columns.tolist()
    
    # Check if we have both classes in training
    unique_train_classes = np.unique(y_train)
    if len(unique_train_classes) < 2:
        print(f"⚠️  WARNING: Training data has only {len(unique_train_classes)} class(es): {unique_train_classes}")
        print(f"   Skipping this fold (not applicable for binary classification training)")
        continue
    
    print(f"Train samples: {len(train_tumor_idx)} (iCCA={sum(y_train==0)}, PDAC={sum(y_train==1)})")
    print(f"Test samples:  {len(test_tumor_idx)} (iCCA={sum(y_test==0)}, PDAC={sum(y_test==1)})")
    
    # Identify organ genes WITHIN this fold's training cohorts
    # Use only tumor samples for organ identification
    train_tumor_meta = train_meta[train_meta["label"].isin([0, 1])]
    
    liver_normal_idx = train_meta[(train_meta["role"] == "normal_liver")].index.tolist()
    icca_tumor_idx = train_tumor_meta[train_tumor_meta["label"] == 0].index.tolist()
    
    pancreas_normal_idx = train_meta[(train_meta["role"] == "normal_pancreas")].index.tolist()
    pdac_tumor_idx = train_tumor_meta[train_tumor_meta["label"] == 1].index.tolist()
    
    liver_genes_mask = np.zeros(len(genes), dtype=bool)
    if len(liver_normal_idx) > 0 and len(icca_tumor_idx) > 0:
        X_liver = X_all.loc[liver_normal_idx].values
        X_icca = X_all.loc[icca_tumor_idx].values
        tumor_mean = X_icca.mean(axis=0)
        normal_mean = X_liver.mean(axis=0)
        liver_genes_mask = (normal_mean - tumor_mean) > 1.5
    
    pancreas_genes_mask = np.zeros(len(genes), dtype=bool)
    if len(pancreas_normal_idx) > 0 and len(pdac_tumor_idx) > 0:
        X_pancreas = X_all.loc[pancreas_normal_idx].values
        X_pdac = X_all.loc[pdac_tumor_idx].values
        tumor_mean = X_pdac.mean(axis=0)
        normal_mean = X_pancreas.mean(axis=0)
        pancreas_genes_mask = (normal_mean - tumor_mean) > 1.5
    
    organ_genes_mask_remove = liver_genes_mask | pancreas_genes_mask
    branch_b_keep_mask = ~organ_genes_mask_remove
    
    n_removed = organ_genes_mask_remove.sum()
    print(f"Organ genes to remove: {n_removed} / {len(genes)} ({100.0*n_removed/len(genes):.2f}%)")
    
    # Rank normalize
    X_train_ranked = rank_normalize(X_train)
    X_test_ranked = rank_normalize(X_test)
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_ranked)
    X_test_scaled = scaler.transform(X_test_ranked)
    
    # ========== Branch A: Unfiltered ==========
    print(f"\nBranch A (All genes):")
    model_a = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=200, random_state=42)
    model_a.fit(X_train_scaled, y_train)
    
    y_pred_proba_a = model_a.predict_proba(X_test_scaled)[:, 1]
    y_pred_a = model_a.predict(X_test_scaled)
    
    auc_a = roc_auc_score(y_test, y_pred_proba_a)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_a).ravel()
    sens_a = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec_a = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"  Test AUC: {auc_a:.4f}, Sensitivity: {sens_a:.4f}, Specificity: {spec_a:.4f}")
    
    cv_results_list.append({
        "fold_id": fold_id,
        "branch": "A_unfiltered",
        "n_genes": len(genes),
        "test_auc": auc_a,
        "test_sensitivity": sens_a,
        "test_specificity": spec_a,
    })
    
    # ========== Branch B: Deconfounded ==========
    print(f"Branch B (Deconfounded):")
    X_train_filtered = X_train_scaled[:, branch_b_keep_mask]
    X_test_filtered = X_test_scaled[:, branch_b_keep_mask]
    
    model_b = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=200, random_state=42)
    model_b.fit(X_train_filtered, y_train)
    
    y_pred_proba_b = model_b.predict_proba(X_test_filtered)[:, 1]
    y_pred_b = model_b.predict(X_test_filtered)
    
    auc_b = roc_auc_score(y_test, y_pred_proba_b)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_b).ravel()
    sens_b = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec_b = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"  Test AUC: {auc_b:.4f}, Sensitivity: {sens_b:.4f}, Specificity: {spec_b:.4f}")
    print(f"  Genes used: {branch_b_keep_mask.sum()} / {len(genes)}")
    
    cv_results_list.append({
        "fold_id": fold_id,
        "branch": "B_deconfounded",
        "n_genes": branch_b_keep_mask.sum(),
        "test_auc": auc_b,
        "test_sensitivity": sens_b,
        "test_specificity": spec_b,
    })
    
    # Improvement
    auc_improvement = auc_b - auc_a
    print(f"  → Improvement over Branch A: {auc_improvement:+.4f}")

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}\n")

cv_results_df = pd.DataFrame(cv_results_list)
results_path = os.path.join(OUT_DIR, "cv_results_fast.csv")
cv_results_df.to_csv(results_path, index=False)

print(cv_results_df.to_string(index=False))

# Calculate mean improvements
branch_a = cv_results_df[cv_results_df["branch"] == "A_unfiltered"].set_index("fold_id")
branch_b = cv_results_df[cv_results_df["branch"] == "B_deconfounded"].set_index("fold_id")

print(f"\n{'='*70}")
print("CROSS-VALIDATION PERFORMANCE")
print(f"{'='*70}")
print(f"Branch A (Unfiltered) AUC: {branch_a['test_auc'].mean():.4f} ± {branch_a['test_auc'].std():.4f}")
print(f"Branch B (Deconfounded) AUC: {branch_b['test_auc'].mean():.4f} ± {branch_b['test_auc'].std():.4f}")
print(f"Mean improvement: {(branch_b['test_auc'].mean() - branch_a['test_auc'].mean()):+.4f}")

print(f"\n[OK] Saved results -> {results_path}")
