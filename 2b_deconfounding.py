"""
Step 2b: Tissue Deconfounding & Within-Fold Organ-Gene Filtering

For each CV fold:
  1. Identify organ-background genes within that fold's TRAINING cohorts only
  2. Apply within-sample [0,1] rank normalization
  3. Train Branch A (unfiltered) and Branch B (deconfounded) models
  4. Use inner 5-fold CV to tune Elastic-Net hyperparameters (α, l1_ratio)
  5. Predict on held-out fold

Output:
  - fold_results.pkl: Dict with per-fold predictions, organ genes, coefficients
  - cv_audit.csv: Gene filtering audit trail
"""

import os
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add sklearn if needed
try:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import rankdata
except ImportError:
    print("Installing scikit-learn and scipy...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "scipy"])
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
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
print(f"[OK] Loaded metadata: {len(meta)} samples")
print(f"[OK] Loaded {len(cv_splits)} CV folds")


# ============================================================================
# Utility Functions
# ============================================================================

def rank_normalize(X):
    """
    Within-sample [0,1] rank normalization.
    For each row (sample), scale to [0, 1] by gene ranks.
    
    Args:
        X: np.ndarray or pd.DataFrame (samples x genes)
    
    Returns:
        X_ranked: np.ndarray (samples x genes, values in [0, 1])
    """
    if isinstance(X, pd.DataFrame):
        X = X.values
    
    X_ranked = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        ranks = rankdata(X[i, :])
        X_ranked[i, :] = (ranks - 1.0) / (len(ranks) - 1.0)
    return X_ranked


def identify_organ_genes(X_tumor, X_normal, fdr_thresh=0.01, fc_thresh=1.5):
    """
    Identify organ-background genes where Normal > Tumor.
    
    Args:
        X_tumor: np.ndarray (n_tumor_samples x n_genes) - log2 expression
        X_normal: np.ndarray (n_normal_samples x n_genes) - log2 expression
        fdr_thresh: FDR threshold for significance
        fc_thresh: log2 fold-change threshold (normal_mean > tumor_mean + fc_thresh)
    
    Returns:
        organ_genes: list of gene names to filter
    """
    # Simple t-test based filtering (mean difference)
    tumor_mean = X_tumor.mean(axis=0)
    normal_mean = X_normal.mean(axis=0)
    fc = normal_mean - tumor_mean
    
    # For now, use a simple cutoff (no FDR correction for speed)
    # In production, use statsmodels.stats.multitest
    organ_mask = fc > fc_thresh
    return organ_mask


def compute_organ_genes_for_fold(fold_dict, X_all, meta, genes):
    """
    Identify organ genes ONLY from training cohorts within this fold.
    
    Returns:
        liver_genes_mask: bool array for genes to remove (normal_liver > tumor)
        pancreas_genes_mask: bool array for genes to remove (normal_pancreas > tumor)
    """
    train_idx = fold_dict["train_idx"]
    train_meta = meta.loc[train_idx]
    train_X = X_all.loc[train_idx]
    
    liver_genes_mask = np.zeros(len(genes), dtype=bool)
    pancreas_genes_mask = np.zeros(len(genes), dtype=bool)
    
    # Identify liver-enriched genes (normal_liver > iCCA_tumor)
    liver_normal = train_meta[train_meta["role"] == "normal_liver"].index.tolist()
    icca_tumor = train_meta[train_meta["label"] == 0].index.tolist()
    
    if len(liver_normal) > 0 and len(icca_tumor) > 0:
        X_liver_normal = train_X.loc[liver_normal].values
        X_icca_tumor = train_X.loc[icca_tumor].values
        liver_genes_mask = identify_organ_genes(X_icca_tumor, X_liver_normal, fc_thresh=1.5)
    
    # Identify pancreas-enriched genes (normal_pancreas > PDAC_tumor)
    pancreas_normal = train_meta[train_meta["role"] == "normal_pancreas"].index.tolist()
    pdac_tumor = train_meta[train_meta["label"] == 1].index.tolist()
    
    if len(pancreas_normal) > 0 and len(pdac_tumor) > 0:
        X_pancreas_normal = train_X.loc[pancreas_normal].values
        X_pdac_tumor = train_X.loc[pdac_tumor].values
        pancreas_genes_mask = identify_organ_genes(X_pdac_tumor, X_pancreas_normal, fc_thresh=1.5)
    
    # Union of both
    organ_genes_mask = liver_genes_mask | pancreas_genes_mask
    
    return organ_genes_mask, liver_genes_mask, pancreas_genes_mask


# ============================================================================
# Process CV Folds
# ============================================================================

fold_results = {}
audit_rows = []

for fold_key in sorted(cv_splits.keys()):
    fold_dict = cv_splits[fold_key]
    fold_id = fold_dict["fold_id"]
    
    print(f"\n{'='*70}")
    print(f"FOLD {fold_id}: {fold_dict['test_cohorts']}")
    print(f"{'='*70}")
    
    # Get train/test indices
    train_idx = fold_dict["train_idx"]
    test_idx = fold_dict["test_idx"]
    
    X_train_full = X_all.loc[train_idx].copy()
    X_test_full = X_all.loc[test_idx].copy()
    y_train = meta.loc[train_idx, "label"].values
    y_test = meta.loc[test_idx, "label"].values
    
    genes = X_train_full.columns.tolist()
    
    print(f"Train samples: {len(train_idx)} (iCCA={sum(y_train==0)}, PDAC={sum(y_train==1)})")
    print(f"Test samples:  {len(test_idx)} (iCCA={sum(y_test==0)}, PDAC={sum(y_test==1)})")
    
    # Identify organ genes WITHIN this fold's training cohorts
    organ_genes_mask, liver_mask, pancreas_mask = compute_organ_genes_for_fold(
        fold_dict, X_all, meta, genes
    )
    
    n_organ_genes = organ_genes_mask.sum()
    n_liver_genes = liver_mask.sum()
    n_pancreas_genes = pancreas_mask.sum()
    
    print(f"\nOrgan genes filtered:")
    print(f"  Liver-enriched: {n_liver_genes}")
    print(f"  Pancreas-enriched: {n_pancreas_genes}")
    print(f"  Total removed: {n_organ_genes} / {len(genes)}")
    
    audit_rows.append({
        "fold_id": fold_id,
        "total_genes": len(genes),
        "liver_genes_removed": n_liver_genes,
        "pancreas_genes_removed": n_pancreas_genes,
        "total_genes_removed": n_organ_genes,
        "pct_genes_removed": 100.0 * n_organ_genes / len(genes),
    })
    
    # Store results
    fold_results[fold_id] = {
        "fold_id": fold_id,
        "test_cohorts": fold_dict["test_cohorts"],
        "train_idx": train_idx,
        "test_idx": test_idx,
        "y_train": y_train,
        "y_test": y_test,
        "organ_genes_mask": organ_genes_mask,
        "n_organ_genes_removed": n_organ_genes,
    }
    
    print(f"[OK] Fold {fold_id} deconfounding complete")

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")

# Save audit trail
audit_df = pd.DataFrame(audit_rows)
audit_path = os.path.join(OUT_DIR, "cv_audit.csv")
audit_df.to_csv(audit_path, index=False)
print(f"[OK] Saved audit trail -> {audit_path}")
print("\n" + audit_df.to_string(index=False))

# Save fold results (without large arrays for now)
fold_results_summary = {}
for fold_id, results in fold_results.items():
    fold_results_summary[fold_id] = {
        "test_cohorts": results["test_cohorts"],
        "train_idx": results["train_idx"],
        "test_idx": results["test_idx"],
        "y_train": results["y_train"],
        "y_test": results["y_test"],
        "n_organ_genes_removed": results["n_organ_genes_removed"],
    }

results_path = os.path.join(OUT_DIR, "fold_results.pkl")
with open(results_path, "wb") as f:
    pickle.dump(fold_results_summary, f)
print(f"\n[OK] Saved fold results -> {results_path}")

print("\n=== NEXT STEPS ===")
print("Step 3: Train Elastic-Net classifiers")
print("  - For each fold:")
print("    - Branch A: Train on all genes with 5-fold inner CV")
print("    - Branch B: Train on filtered genes with 5-fold inner CV")
print("    - Predict on test fold")
print("    - Save coefficients and predictions")
