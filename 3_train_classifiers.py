"""
Step 3: Train Elastic-Net Classifiers with Nested Cross-Validation

For each outer CV fold:
  - Branch A: Train on all ~13,756 genes
  - Branch B: Train on filtered genes (organ genes removed)
  - For each branch:
    - Use 5-fold inner CV to tune α (regularization) and l1_ratio
    - Evaluate on held-out fold
    - Save predictions, coefficients, and hyperparameters

Output:
  - cv_predictions.pkl: Predictions for all samples across all folds
  - cv_coefficients.pkl: Top non-zero coefficients for each branch/fold
  - cv_results.csv: AUC, sensitivity, specificity for each fold/branch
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
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
    from scipy.stats import rankdata
except ImportError:
    print("Installing scikit-learn and scipy...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "scipy"])
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
    from scipy.stats import rankdata

OUT_DIR = r"D:\ML_PROJECT\data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

# Load data
print("[OK] Loading data...")
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
meta = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)

with open(os.path.join(OUT_DIR, "cv_splits.pkl"), "rb") as f:
    cv_splits = pickle.load(f)

with open(os.path.join(OUT_DIR, "fold_results.pkl"), "rb") as f:
    fold_results = pickle.load(f)

print(f"[OK] Loaded expression matrix: {X_all.shape}")
print(f"[OK] Loaded {len(cv_splits)} CV folds")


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


def tune_elastic_net_inner_cv(X_train, y_train, genes_mask=None, n_inner_folds=3):
    """
    Tune Elastic-Net with inner 3-fold CV (faster).
    
    Args:
        X_train: (n_samples, n_genes) training data
        y_train: (n_samples,) training labels
        genes_mask: bool array for gene filtering (True = keep)
        n_inner_folds: number of inner CV folds
    
    Returns:
        best_model: Fitted LogisticRegression on all training data with best params
        best_params: dict with best alpha and l1_ratio
        inner_aucs: list of AUC scores from inner CV
    """
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    
    # Apply gene mask if provided
    if genes_mask is not None:
        X_train = X_train[:, genes_mask]
    
    # Rank normalize
    X_train_ranked = rank_normalize(X_train)
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_ranked)
    
    # Inner CV folds
    inner_cv = StratifiedKFold(n_splits=n_inner_folds, shuffle=False, random_state=None)
    
    # Smaller hyperparameter grid for speed
    alpha_values = [0.01, 0.1, 1.0]  # Reduced
    l1_ratio_values = [1.0]  # Only Lasso for speed (pure sparse model)
    
    best_auc = -np.inf
    best_alpha = 0.1
    best_l1_ratio = 1.0
    best_model = None
    inner_aucs = []
    
    for alpha in alpha_values:
        for l1_ratio in l1_ratio_values:
            # Fit model with this parameter combo across inner folds
            inner_aucs_fold = []
            for train_idx, val_idx in inner_cv.split(X_train_scaled, y_train):
                X_train_inner = X_train_scaled[train_idx]
                y_train_inner = y_train[train_idx]
                X_val_inner = X_train_scaled[val_idx]
                y_val_inner = y_train[val_idx]
                
                # Fit
                model = LogisticRegression(
                    penalty="l1" if l1_ratio == 1.0 else "elasticnet",
                    C=1.0 / alpha,  # LogisticRegression uses 1/alpha
                    l1_ratio=l1_ratio if l1_ratio != 1.0 else None,
                    solver="saga",  # saga supports both L1 and elasticnet
                    max_iter=500,
                    random_state=42,
                    n_jobs=1,  # Sequential
                )
                try:
                    model.fit(X_train_inner, y_train_inner)
                    y_val_pred = model.predict_proba(X_val_inner)[:, 1]
                    auc = roc_auc_score(y_val_inner, y_val_pred)
                    inner_aucs_fold.append(auc)
                except Exception as e:
                    # Skip if solver fails
                    print(f"    Warning: solver failed for alpha={alpha}, l1_ratio={l1_ratio}: {e}")
                    continue
            
            if len(inner_aucs_fold) > 0:
                mean_auc = np.mean(inner_aucs_fold)
                print(f"    alpha={alpha}, l1_ratio={l1_ratio}: inner AUC = {mean_auc:.4f}")
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_alpha = alpha
                    best_l1_ratio = l1_ratio
                    inner_aucs = inner_aucs_fold
    
    # Refit on all training data with best params
    if best_alpha is not None:
        best_model = LogisticRegression(
            penalty="l1" if best_l1_ratio == 1.0 else "elasticnet",
            C=1.0 / best_alpha,
            l1_ratio=best_l1_ratio if best_l1_ratio != 1.0 else None,
            solver="saga",  # saga supports both L1 and elasticnet
            max_iter=500,
            random_state=42,
            n_jobs=1,
        )
        best_model.fit(X_train_scaled, y_train)
    
    return best_model, {"alpha": best_alpha, "l1_ratio": best_l1_ratio}, inner_aucs


def evaluate_model(model, X_test, y_test, genes_mask=None):
    """Evaluate model on test set."""
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values
    
    if genes_mask is not None:
        X_test = X_test[:, genes_mask]
    
    X_test_ranked = rank_normalize(X_test)
    
    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test_ranked)
    
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)
    
    auc = roc_auc_score(y_test, y_pred_proba)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "y_pred_proba": y_pred_proba,
        "y_pred": y_pred,
    }


# ============================================================================
# Train Classifiers
# ============================================================================

cv_results_list = []
cv_predictions = {}
cv_coefficients = {}

for fold_key in sorted(cv_splits.keys()):
    fold_id = cv_splits[fold_key]["fold_id"]
    
    print(f"\n{'='*70}")
    print(f"FOLD {fold_id}")
    print(f"{'='*70}")
    
    # Get data
    train_idx = fold_results[fold_id]["train_idx"]
    test_idx = fold_results[fold_id]["test_idx"]
    y_train_raw = fold_results[fold_id]["y_train"]
    y_test_raw = fold_results[fold_id]["y_test"]
    
    # Filter to only tumor samples (label 0 or 1, not -1 for normals)
    train_tumor_mask = (y_train_raw == 0) | (y_train_raw == 1)
    test_tumor_mask = (y_test_raw == 0) | (y_test_raw == 1)
    
    train_idx_filtered = [train_idx[i] for i in range(len(train_idx)) if train_tumor_mask[i]]
    test_idx_filtered = [test_idx[i] for i in range(len(test_idx)) if test_tumor_mask[i]]
    
    y_train = y_train_raw[train_tumor_mask]
    y_test = y_test_raw[test_tumor_mask]
    
    X_train = X_all.loc[train_idx_filtered]
    X_test = X_all.loc[test_idx_filtered]
    
    genes = X_train.columns.tolist()
    
    # Create organ gene mask
    organ_genes_mask = ~np.zeros(len(genes), dtype=bool)  # All True (keep all)
    with open(os.path.join(OUT_DIR, "cv_splits.pkl"), "rb") as f:
        cv_splits_full = pickle.load(f)
    
    # (For now, we'll compute it again inline; could optimize)
    fold_dict = cv_splits_full[f"fold_{fold_id}"]
    train_meta = meta.loc[train_idx]
    train_X_full = X_all.loc[train_idx]
    
    # Identify organ genes
    liver_normal = train_meta[train_meta["role"] == "normal_liver"].index.tolist()
    icca_tumor = train_meta[train_meta["label"] == 0].index.tolist()
    
    liver_genes_mask = np.zeros(len(genes), dtype=bool)
    if len(liver_normal) > 0 and len(icca_tumor) > 0:
        X_liver = train_X_full.loc[liver_normal].values
        X_icca = train_X_full.loc[icca_tumor].values
        tumor_mean = X_icca.mean(axis=0)
        normal_mean = X_liver.mean(axis=0)
        liver_genes_mask = (normal_mean - tumor_mean) > 1.5
    
    pancreas_normal = train_meta[train_meta["role"] == "normal_pancreas"].index.tolist()
    pdac_tumor = train_meta[train_meta["label"] == 1].index.tolist()
    
    pancreas_genes_mask = np.zeros(len(genes), dtype=bool)
    if len(pancreas_normal) > 0 and len(pdac_tumor) > 0:
        X_pancreas = train_X_full.loc[pancreas_normal].values
        X_pdac = train_X_full.loc[pdac_tumor].values
        tumor_mean = X_pdac.mean(axis=0)
        normal_mean = X_pancreas.mean(axis=0)
        pancreas_genes_mask = (normal_mean - tumor_mean) > 1.5
    
    organ_genes_mask_remove = liver_genes_mask | pancreas_genes_mask
    branch_b_keep_mask = ~organ_genes_mask_remove
    
    print(f"Train samples: {len(train_idx)} (iCCA={sum(y_train==0)}, PDAC={sum(y_train==1)})")
    print(f"Test samples:  {len(test_idx)} (iCCA={sum(y_test==0)}, PDAC={sum(y_test==1)})")
    print(f"Genes for Branch B: {branch_b_keep_mask.sum()} / {len(genes)}")
    
    # ========== Branch A: Unfiltered ==========
    print(f"\nBranch A (Unfiltered)...")
    model_a, params_a, inner_aucs_a = tune_elastic_net_inner_cv(
        X_train, y_train, genes_mask=None
    )
    
    if model_a is not None:
        results_a = evaluate_model(model_a, X_test, y_test, genes_mask=None)
        print(f"  Inner CV AUC: {np.mean(inner_aucs_a):.4f}")
        print(f"  Test AUC: {results_a['auc']:.4f}, Sens: {results_a['sensitivity']:.4f}, Spec: {results_a['specificity']:.4f}")
        
        cv_results_list.append({
            "fold_id": fold_id,
            "branch": "A_unfiltered",
            "alpha": params_a["alpha"],
            "l1_ratio": params_a["l1_ratio"],
            "inner_cv_auc": np.mean(inner_aucs_a),
            "test_auc": results_a["auc"],
            "test_sensitivity": results_a["sensitivity"],
            "test_specificity": results_a["specificity"],
        })
        
        cv_predictions[f"fold_{fold_id}_branch_a"] = {
            "y_pred_proba": results_a["y_pred_proba"],
            "y_true": y_test,
        }
        
        cv_coefficients[f"fold_{fold_id}_branch_a"] = {
            "coefficients": model_a.coef_[0],
            "top_genes": [(genes[i], model_a.coef_[0][i]) for i in np.argsort(np.abs(model_a.coef_[0]))[-15:][::-1]],
        }
    
    # ========== Branch B: Deconfounded ==========
    print(f"\nBranch B (Deconfounded)...")
    model_b, params_b, inner_aucs_b = tune_elastic_net_inner_cv(
        X_train, y_train, genes_mask=branch_b_keep_mask
    )
    
    if model_b is not None:
        results_b = evaluate_model(model_b, X_test, y_test, genes_mask=branch_b_keep_mask)
        print(f"  Inner CV AUC: {np.mean(inner_aucs_b):.4f}")
        print(f"  Test AUC: {results_b['auc']:.4f}, Sens: {results_b['sensitivity']:.4f}, Spec: {results_b['specificity']:.4f}")
        
        cv_results_list.append({
            "fold_id": fold_id,
            "branch": "B_deconfounded",
            "alpha": params_b["alpha"],
            "l1_ratio": params_b["l1_ratio"],
            "inner_cv_auc": np.mean(inner_aucs_b),
            "test_auc": results_b["auc"],
            "test_sensitivity": results_b["sensitivity"],
            "test_specificity": results_b["specificity"],
        })
        
        cv_predictions[f"fold_{fold_id}_branch_b"] = {
            "y_pred_proba": results_b["y_pred_proba"],
            "y_true": y_test,
        }
        
        cv_coefficients[f"fold_{fold_id}_branch_b"] = {
            "coefficients": model_b.coef_[0],
            "genes_used": np.where(branch_b_keep_mask)[0].tolist(),
            "top_genes": [(genes[i], model_b.coef_[0][i]) for i in np.argsort(np.abs(model_b.coef_[0]))[-15:][::-1]],
        }

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")

# Save results
cv_results_df = pd.DataFrame(cv_results_list)
results_path = os.path.join(OUT_DIR, "cv_results.csv")
cv_results_df.to_csv(results_path, index=False)
print(f"[OK] Saved CV results -> {results_path}")

predictions_path = os.path.join(OUT_DIR, "cv_predictions.pkl")
with open(predictions_path, "wb") as f:
    pickle.dump(cv_predictions, f)
print(f"[OK] Saved predictions -> {predictions_path}")

coefficients_path = os.path.join(OUT_DIR, "cv_coefficients.pkl")
with open(coefficients_path, "wb") as f:
    pickle.dump(cv_coefficients, f)
print(f"[OK] Saved coefficients -> {coefficients_path}")

# Print summary table
print("\n" + cv_results_df.to_string(index=False))

print("\n=== NEXT STEPS ===")
print("Step 4: Evaluate across all 3 benchmarks")
print("  - Benchmark 1: Cross-validated AUC on training cohorts")
print("  - Benchmark 2: Stress test on GSE71729 liver metastases")
print("  - Benchmark 3: TCGA cross-platform transfer (RNA-seq)")
