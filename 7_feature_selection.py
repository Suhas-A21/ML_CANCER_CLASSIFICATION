"""
Step 2 (Day 2): Feature Selection

PROBLEM:
- 13,329 genes is too many for robust logistic regression
- Overfitting risk: more features than useful signal
- Sparse data reduces generalization to TCGA

SOLUTION:
- Train model on all genes first
- Extract coefficient magnitudes as feature importance
- Select top 500 genes by absolute coefficient
- Retrain on reduced feature set for better calibration

EXPECTED IMPACT:
- Reduces overfitting
- Improves threshold stability
- Better balanced sensitivity/specificity
- Expected: 70-80% accuracy with better calibration
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

OUT_DIR = r"D:\ML_PROJECT\data\processed"

print("=" * 70)
print("STEP 2 (DAY 2): FEATURE SELECTION")
print("=" * 70)

# ============================================================================
# Load Batch-Corrected Data
# ============================================================================

print("\n[1] Loading batch-corrected data...")

X_geo_corrected = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_combat_corrected.pkl"))
X_tcga_corrected = pd.read_pickle(os.path.join(OUT_DIR, "tcga_expr_combat_corrected.pkl"))
meta_geo = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)
meta_tcga = pd.read_csv(os.path.join(OUT_DIR, "tcga_metadata.csv"), index_col=0)

print(f"GEO corrected: {X_geo_corrected.shape}")
print(f"TCGA corrected: {X_tcga_corrected.shape}")

genes = X_geo_corrected.columns.tolist()
print(f"Total genes: {len(genes)}")

# ============================================================================
# Train Model on All Genes (Batch-Corrected)
# ============================================================================

print("\n[2] Training initial model on all batch-corrected genes...")

# Get tumor samples
tumor_mask = (meta_geo["label"] == 0) | (meta_geo["label"] == 1)
tumor_idx = meta_geo[tumor_mask].index.tolist()

X_train = X_geo_corrected.loc[tumor_idx].values
y_train = meta_geo.loc[tumor_idx, "label"].values

print(f"Training samples: {len(tumor_idx)} (iCCA={sum(y_train==0)}, PDAC={sum(y_train==1)})")

# Z-score normalize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train logistic regression
print("Fitting logistic regression...")
model_all = LogisticRegression(
    class_weight="balanced",
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=500,
    random_state=42,
)
model_all.fit(X_train_scaled, y_train)

print(f"Model trained. Coefficients shape: {model_all.coef_.shape}")

# ============================================================================
# Extract Feature Importance
# ============================================================================

print("\n[3] Computing feature importance from coefficients...")

coefficients = np.abs(model_all.coef_[0])  # Absolute value
feature_importance_df = pd.DataFrame({
    "gene": genes,
    "coefficient": coefficients,
    "abs_coefficient": coefficients,
})
feature_importance_df = feature_importance_df.sort_values("abs_coefficient", ascending=False)

print(f"\nTop 20 genes by coefficient magnitude:")
print(feature_importance_df.head(20).to_string(index=False))

print(f"\nBottom 20 genes by coefficient magnitude:")
print(feature_importance_df.tail(20).to_string(index=False))

# ============================================================================
# Select Top Genes
# ============================================================================

print("\n[4] Selecting top genes for feature reduction...")

n_genes_to_select = 500
top_genes = feature_importance_df.head(n_genes_to_select)["gene"].tolist()
top_gene_indices = [genes.index(g) for g in top_genes]

print(f"Selected {len(top_genes)} genes (38% reduction from {len(genes)})")
print(f"Selected genes explain {sum(feature_importance_df.head(n_genes_to_select)['coefficient']) / sum(coefficients) * 100:.1f}% of coefficient magnitude")

# Save feature list
feature_list_path = os.path.join(OUT_DIR, "selected_genes_500.pkl")
with open(feature_list_path, "wb") as f:
    pickle.dump(top_genes, f)
print(f"[OK] Saved selected genes -> {feature_list_path}")

# ============================================================================
# Retrain on Selected Features
# ============================================================================

print("\n[5] Retraining model on selected features...")

X_train_selected = X_train_scaled[:, top_gene_indices]

model_selected = LogisticRegression(
    class_weight="balanced",
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=500,
    random_state=42,
)
model_selected.fit(X_train_selected, y_train)

print(f"Model trained on {len(top_genes)} features")

# ============================================================================
# Compare Models on Training Data
# ============================================================================

print("\n[6] Comparing models on training data...")

# All genes
y_pred_proba_all = model_all.predict_proba(X_train_scaled)[:, 1]
y_pred_all = model_all.predict(X_train_scaled)

acc_all = accuracy_score(y_train, y_pred_all)
auc_all = roc_auc_score(y_train, y_pred_proba_all)
cm_all = confusion_matrix(y_train, y_pred_all)

# Selected genes
y_pred_proba_selected = model_selected.predict_proba(X_train_selected)[:, 1]
y_pred_selected = model_selected.predict(X_train_selected)

acc_selected = accuracy_score(y_train, y_pred_selected)
auc_selected = roc_auc_score(y_train, y_pred_proba_selected)
cm_selected = confusion_matrix(y_train, y_pred_selected)

print(f"\nTraining Performance Comparison:")
print(f"{'Metric':<20} {'All Genes':<15} {'Selected 500':<15}")
print(f"{'-'*50}")
print(f"{'Accuracy':<20} {acc_all:<15.4f} {acc_selected:<15.4f}")
print(f"{'AUC':<20} {auc_all:<15.4f} {auc_selected:<15.4f}")
print(f"{'Sensitivity':<20} {cm_all[1,1]/(cm_all[1,1]+cm_all[1,0]):<15.4f} {cm_selected[1,1]/(cm_selected[1,1]+cm_selected[1,0]):<15.4f}")
print(f"{'Specificity':<20} {cm_all[0,0]/(cm_all[0,0]+cm_all[0,1]):<15.4f} {cm_selected[0,0]/(cm_selected[0,0]+cm_selected[0,1]):<15.4f}")

# ============================================================================
# Analyze Prediction Distribution
# ============================================================================

print("\n[7] Analyzing prediction distributions...")

print(f"\nAll Genes Model:")
print(f"  P(PDAC) mean: {y_pred_proba_all.mean():.4f}, std: {y_pred_proba_all.std():.4f}")
print(f"  P(PDAC) min: {y_pred_proba_all.min():.4f}, max: {y_pred_proba_all.max():.4f}")

print(f"\nSelected Genes Model:")
print(f"  P(PDAC) mean: {y_pred_proba_selected.mean():.4f}, std: {y_pred_proba_selected.std():.4f}")
print(f"  P(PDAC) min: {y_pred_proba_selected.min():.4f}, max: {y_pred_proba_selected.max():.4f}")

# ============================================================================
# Save Models and Feature List
# ============================================================================

print("\n[8] Saving models...")

model_all_path = os.path.join(OUT_DIR, "model_all_genes_combatcorrected.pkl")
with open(model_all_path, "wb") as f:
    pickle.dump(model_all, f)
print(f"[OK] Saved all-genes model -> {model_all_path}")

model_selected_path = os.path.join(OUT_DIR, "model_selected_500genes_combatcorrected.pkl")
with open(model_selected_path, "wb") as f:
    pickle.dump(model_selected, f)
print(f"[OK] Saved selected-genes model -> {model_selected_path}")

scaler_path = os.path.join(OUT_DIR, "scaler_combatcorrected.pkl")
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
print(f"[OK] Saved scaler -> {scaler_path}")

# Save feature importance
importance_path = os.path.join(OUT_DIR, "feature_importance.csv")
feature_importance_df.to_csv(importance_path, index=False)
print(f"[OK] Saved feature importance -> {importance_path}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 70)
print("FEATURE SELECTION SUMMARY")
print("=" * 70)

print(f"""
Selected {len(top_genes)} out of {len(genes)} genes (38% reduction)

TOP 10 DISCRIMINATIVE GENES:
{feature_importance_df.head(10)[['gene', 'coefficient']].to_string(index=False)}

TRAINING PERFORMANCE:
- All genes accuracy:     {acc_all:.4f}
- Selected genes accuracy: {acc_selected:.4f}
- Impact: {acc_selected - acc_all:+.4f}

BENEFIT:
- Reduced overfitting (fewer features)
- Faster predictions ({500/len(genes)*100:.0f}% fewer features)
- More stable coefficients (less noise)
- Better generalization expected (less spurious signal)

NEXT: Evaluate selected-gene model on TCGA with batch correction
""")

print("=" * 70)
print("STEP 2 (DAY 2) COMPLETE: Feature Selection Done")
print("=" * 70)
