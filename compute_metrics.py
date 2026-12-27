"""
Compute detailed accuracy and loss metrics from the trained models
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, log_loss, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)
from scipy.stats import rankdata

OUT_DIR = r"D:\ML_PROJECT\data\processed"

# Load data
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
X_tcga = pd.read_pickle(os.path.join(OUT_DIR, "tcga_expr_log2tpm.pkl"))
meta_geo = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)
meta_tcga = pd.read_csv(os.path.join(OUT_DIR, "tcga_metadata.csv"), index_col=0)

with open(os.path.join(OUT_DIR, "final_model_a.pkl"), "rb") as f:
    model_a = pickle.load(f)
with open(os.path.join(OUT_DIR, "final_model_b.pkl"), "rb") as f:
    model_b = pickle.load(f)
with open(os.path.join(OUT_DIR, "locked_organ_genes.pkl"), "rb") as f:
    organ_data = pickle.load(f)

locked_organ_genes_mask = organ_data["organ_genes_mask"]
genes = X_all.columns.tolist()

def rank_normalize(X):
    if isinstance(X, pd.DataFrame):
        X = X.values
    X_ranked = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        ranks = rankdata(X[i, :])
        X_ranked[i, :] = (ranks - 1.0) / (len(ranks) - 1.0)
    return X_ranked

# ============================================================================
# Benchmark 1: Training Data (In-Sample)
# ============================================================================

print("=" * 70)
print("BENCHMARK 1: IN-SAMPLE TRAINING PERFORMANCE")
print("=" * 70)

tumor_mask = (meta_geo["label"] == 0) | (meta_geo["label"] == 1)
tumor_idx = meta_geo[tumor_mask].index.tolist()

X_train = X_all.loc[tumor_idx].values
y_train = meta_geo.loc[tumor_idx, "label"].values

X_train_ranked = rank_normalize(X_train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_ranked)

# Branch A
y_pred_a_proba = model_a.predict_proba(X_train_scaled)[:, 1]
y_pred_a = model_a.predict(X_train_scaled)

acc_a = accuracy_score(y_train, y_pred_a)
loss_a = log_loss(y_train, y_pred_a_proba)
prec_a = precision_score(y_train, y_pred_a)
rec_a = recall_score(y_train, y_pred_a)
f1_a = f1_score(y_train, y_pred_a)
auc_a = roc_auc_score(y_train, y_pred_a_proba)

print(f"\nBranch A (Unfiltered) - n={len(tumor_idx)}:")
print(f"  Accuracy:   {acc_a:.4f}")
print(f"  Loss (CE):  {loss_a:.6f}")
print(f"  Precision:  {prec_a:.4f}")
print(f"  Recall:     {rec_a:.4f}")
print(f"  F1-Score:   {f1_a:.4f}")
print(f"  AUC:        {auc_a:.4f}")

# Branch B
X_train_filtered = X_train_scaled[:, ~locked_organ_genes_mask]
y_pred_b_proba = model_b.predict_proba(X_train_filtered)[:, 1]
y_pred_b = model_b.predict(X_train_filtered)

acc_b = accuracy_score(y_train, y_pred_b)
loss_b = log_loss(y_train, y_pred_b_proba)
prec_b = precision_score(y_train, y_pred_b)
rec_b = recall_score(y_train, y_pred_b)
f1_b = f1_score(y_train, y_pred_b)
auc_b = roc_auc_score(y_train, y_pred_b_proba)

print(f"\nBranch B (Deconfounded) - n={len(tumor_idx)}:")
print(f"  Accuracy:   {acc_b:.4f}")
print(f"  Loss (CE):  {loss_b:.6f}")
print(f"  Precision:  {prec_b:.4f}")
print(f"  Recall:     {rec_b:.4f}")
print(f"  F1-Score:   {f1_b:.4f}")
print(f"  AUC:        {auc_b:.4f}")

# ============================================================================
# Benchmark 2: GSE71729 Cross-Cohort
# ============================================================================

print("\n" + "=" * 70)
print("BENCHMARK 2: GSE71729 (All samples)")
print("=" * 70)

livermet_idx = meta_geo[meta_geo["cohort"] == "GSE71729"].index.tolist()
X_livermet = X_all.loc[livermet_idx].values
y_livermet = meta_geo.loc[livermet_idx, "label"].values

X_livermet_ranked = rank_normalize(X_livermet)
X_livermet_scaled = scaler.transform(X_livermet_ranked)

# Filter to tumor samples only for metrics
tumor_mask_livermet = (y_livermet == 0) | (y_livermet == 1)
X_livermet_tumor = X_livermet_scaled[tumor_mask_livermet]
y_livermet_tumor = y_livermet[tumor_mask_livermet]

if len(np.unique(y_livermet_tumor)) > 1:
    # Branch A
    y_pred_livermet_a_proba = model_a.predict_proba(X_livermet_tumor)[:, 1]
    y_pred_livermet_a = model_a.predict(X_livermet_tumor)
    
    acc_livermet_a = accuracy_score(y_livermet_tumor, y_pred_livermet_a)
    loss_livermet_a = log_loss(y_livermet_tumor, y_pred_livermet_a_proba)
    
    print(f"\nBranch A (Unfiltered) - n={len(y_livermet_tumor)} tumor samples:")
    print(f"  Accuracy:   {acc_livermet_a:.4f}")
    print(f"  Loss (CE):  {loss_livermet_a:.6f}")
    
    # Branch B
    X_livermet_filtered = X_livermet_scaled[tumor_mask_livermet][:, ~locked_organ_genes_mask]
    y_pred_livermet_b_proba = model_b.predict_proba(X_livermet_filtered)[:, 1]
    y_pred_livermet_b = model_b.predict(X_livermet_filtered)
    
    acc_livermet_b = accuracy_score(y_livermet_tumor, y_pred_livermet_b)
    loss_livermet_b = log_loss(y_livermet_tumor, y_pred_livermet_b_proba)
    
    print(f"\nBranch B (Deconfounded) - n={len(y_livermet_tumor)} tumor samples:")
    print(f"  Accuracy:   {acc_livermet_b:.4f}")
    print(f"  Loss (CE):  {loss_livermet_b:.6f}")
else:
    print("Single class only - metrics N/A")

# ============================================================================
# Benchmark 3: TCGA Transfer
# ============================================================================

print("\n" + "=" * 70)
print("BENCHMARK 3: TCGA RNA-seq TRANSFER")
print("=" * 70)

tcga_genes = X_tcga.columns.tolist()
common_genes = [g for g in genes if g in tcga_genes]
common_idx_tcga = [tcga_genes.index(g) for g in common_genes]
common_idx_geo = [genes.index(g) for g in common_genes]

X_tcga_aligned = X_tcga.iloc[:, common_idx_tcga].values
y_tcga = meta_tcga["label"].values

X_tcga_ranked = rank_normalize(X_tcga_aligned)
scaler_tcga = StandardScaler()
X_train_common = X_train_ranked[:, common_idx_geo]
scaler_tcga.fit(X_train_common)
X_tcga_scaled = scaler_tcga.transform(X_tcga_ranked)

# Refit models on common genes
model_a_common = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
    penalty="l2", C=1.0, solver="lbfgs", max_iter=200, random_state=42
)
model_a_common.fit(X_train_common, y_train)
y_pred_tcga_a_proba = model_a_common.predict_proba(X_tcga_scaled)[:, 1]
y_pred_tcga_a = model_a_common.predict(X_tcga_scaled)

acc_tcga_a = accuracy_score(y_tcga, y_pred_tcga_a)
loss_tcga_a = log_loss(y_tcga, y_pred_tcga_a_proba)
prec_tcga_a = precision_score(y_tcga, y_pred_tcga_a, zero_division=0)
rec_tcga_a = recall_score(y_tcga, y_pred_tcga_a, zero_division=0)
f1_tcga_a = f1_score(y_tcga, y_pred_tcga_a, zero_division=0)
auc_tcga_a = roc_auc_score(y_tcga, y_pred_tcga_a_proba)
tn, fp, fn, tp = confusion_matrix(y_tcga, y_pred_tcga_a).ravel()

print(f"\nBranch A (Unfiltered) - n={len(y_tcga)} (iCCA={sum(y_tcga==0)}, PDAC={sum(y_tcga==1)}):")
print(f"  Accuracy:   {acc_tcga_a:.4f}")
print(f"  Loss (CE):  {loss_tcga_a:.6f}")
print(f"  Precision:  {prec_tcga_a:.4f}")
print(f"  Recall:     {rec_tcga_a:.4f}")
print(f"  F1-Score:   {f1_tcga_a:.4f}")
print(f"  AUC:        {auc_tcga_a:.4f}")
print(f"  Confusion:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# Branch B
locked_organ_mask_common = locked_organ_genes_mask[common_idx_geo]
X_train_b_common = X_train_common[:, ~locked_organ_mask_common]
model_b_common = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
    penalty="l2", C=1.0, solver="lbfgs", max_iter=200, random_state=42
)
model_b_common.fit(X_train_b_common, y_train)
X_tcga_b_scaled = X_tcga_scaled[:, ~locked_organ_mask_common]
y_pred_tcga_b_proba = model_b_common.predict_proba(X_tcga_b_scaled)[:, 1]
y_pred_tcga_b = model_b_common.predict(X_tcga_b_scaled)

acc_tcga_b = accuracy_score(y_tcga, y_pred_tcga_b)
loss_tcga_b = log_loss(y_tcga, y_pred_tcga_b_proba)
prec_tcga_b = precision_score(y_tcga, y_pred_tcga_b, zero_division=0)
rec_tcga_b = recall_score(y_tcga, y_pred_tcga_b, zero_division=0)
f1_tcga_b = f1_score(y_tcga, y_pred_tcga_b, zero_division=0)
auc_tcga_b = roc_auc_score(y_tcga, y_pred_tcga_b_proba)
tn, fp, fn, tp = confusion_matrix(y_tcga, y_pred_tcga_b).ravel()

print(f"\nBranch B (Deconfounded) - n={len(y_tcga)} (iCCA={sum(y_tcga==0)}, PDAC={sum(y_tcga==1)}):")
print(f"  Accuracy:   {acc_tcga_b:.4f}")
print(f"  Loss (CE):  {loss_tcga_b:.6f}")
print(f"  Precision:  {prec_tcga_b:.4f}")
print(f"  Recall:     {rec_tcga_b:.4f}")
print(f"  F1-Score:   {f1_tcga_b:.4f}")
print(f"  AUC:        {auc_tcga_b:.4f}")
print(f"  Confusion:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# ============================================================================
# Summary Table
# ============================================================================

print("\n" + "=" * 70)
print("COMPREHENSIVE METRICS SUMMARY")
print("=" * 70)

results = [
    ["Benchmark 1: Training", "Branch A", f"{acc_a:.4f}", f"{loss_a:.6f}", f"{auc_a:.4f}"],
    ["", "Branch B", f"{acc_b:.4f}", f"{loss_b:.6f}", f"{auc_b:.4f}"],
    ["Benchmark 3: TCGA", "Branch A", f"{acc_tcga_a:.4f}", f"{loss_tcga_a:.6f}", f"{auc_tcga_a:.4f}"],
    ["", "Branch B", f"{acc_tcga_b:.4f}", f"{loss_tcga_b:.6f}", f"{auc_tcga_b:.4f}"],
]

df_summary = pd.DataFrame(results, columns=["Benchmark", "Branch", "Accuracy", "Loss (CE)", "AUC"])
print("\n" + df_summary.to_string(index=False))

# Save summary
summary_path = os.path.join(OUT_DIR, "metrics_summary.csv")
df_summary.to_csv(summary_path, index=False)
print(f"\n[OK] Saved metrics summary -> {summary_path}")
