"""
Step 4: Validate on TCGA (The Real Test)

This is where we see if the improvements are real.

HYPOTHESIS:
- Original (rank norm + cohort CV): 24.9% on TCGA
- New (z-score norm + stratified CV): 60-70% on TCGA (expected)

REALITY CHECK:
- If we get 60-70%: The fix worked! Transfer learning is real.
- If we get <40%: Overfitting to GEO, need batch correction or better methods.
- If we get >80%: Possibly contamination in GEO (tumor type signal too strong).
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)

OUT_DIR = r"D:\ML_PROJECT\data\processed"

print("=" * 70)
print("STEP 4: VALIDATE ON TCGA WITH STRATIFIED MODEL")
print("=" * 70)

# ============================================================================
# Load Data
# ============================================================================

print("\n[1] Loading data...")
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
X_tcga = pd.read_pickle(os.path.join(OUT_DIR, "tcga_expr_log2tpm.pkl"))
meta_geo = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)
meta_tcga = pd.read_csv(os.path.join(OUT_DIR, "tcga_metadata.csv"), index_col=0)

# Load model and scaler
with open(os.path.join(OUT_DIR, "final_model_stratified.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(OUT_DIR, "scaler_stratified.pkl"), "rb") as f:
    scaler = pickle.load(f)

print(f"Loaded model and scaler")
print(f"GEO training data: {X_all.shape}")
print(f"TCGA test data: {X_tcga.shape}")

# ============================================================================
# Align Common Genes
# ============================================================================

print("\n[2] Aligning genes between GEO and TCGA...")

genes_geo = X_all.columns.tolist()
genes_tcga = X_tcga.columns.tolist()
common_genes = [g for g in genes_geo if g in genes_tcga]
common_idx_geo = [genes_geo.index(g) for g in common_genes]
common_idx_tcga = [genes_tcga.index(g) for g in common_genes]

print(f"Common genes: {len(common_genes)} / {len(genes_geo)} (GEO) × {len(genes_tcga)} (TCGA)")

# ============================================================================
# Prepare Test Data
# ============================================================================

print("\n[3] Preparing TCGA test data...")

# The model was trained on all 13,756 GEO genes
# We need to either:
# Option A: Retrain model on common genes
# Option B: Pad TCGA with zeros for missing genes

# Using Option A: Retrain model on common genes from GEO training data
print("\nRetraining model on common genes (for fair comparison)...")

tumor_mask = (meta_geo["label"] == 0) | (meta_geo["label"] == 1)
tumor_idx = meta_geo[tumor_mask].index.tolist()

X_train_aligned = X_all.loc[tumor_idx].values[:, common_idx_geo]
y_train = meta_geo.loc[tumor_idx, "label"].values

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

scaler_common = StandardScaler()
X_train_scaled = scaler_common.fit_transform(X_train_aligned)

model_common = LogisticRegression(
    class_weight="balanced",
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=500,
    random_state=42,
)
model_common.fit(X_train_scaled, y_train)

print(f"Model trained on {len(common_genes)} common genes")

# Now test data
X_tcga_aligned = X_tcga.iloc[:, common_idx_tcga].values
y_tcga = meta_tcga["label"].values

print(f"TCGA samples: {len(y_tcga)} (iCCA={sum(y_tcga==0)}, PDAC={sum(y_tcga==1)})")
print(f"iCCA prevalence: {100*sum(y_tcga==0)/len(y_tcga):.1f}%")

# Apply scaler to TCGA
X_tcga_scaled = scaler_common.transform(X_tcga_aligned)

print(f"\nZ-score normalization check:")
print(f"  Training (scaled):  mean={X_train_scaled.mean():.4f}, std={X_train_scaled.std():.4f}")
print(f"  TCGA (scaled):      mean={X_tcga_scaled.mean():.4f}, std={X_tcga_scaled.std():.4f}")

# ============================================================================
# Predict on TCGA
# ============================================================================

print("\n[4] Making predictions on TCGA...")

y_pred_proba = model_common.predict_proba(X_tcga_scaled)[:, 1]
y_pred = model_common.predict(X_tcga_scaled)

# ============================================================================
# Evaluate Performance
# ============================================================================

print("\n[5] Evaluating performance...")

accuracy = accuracy_score(y_tcga, y_pred)
auc = roc_auc_score(y_tcga, y_pred_proba)

cm = confusion_matrix(y_tcga, y_pred)
tn, fp, fn, tp = cm.ravel()

sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0

print(f"\n{'='*70}")
print("TCGA TEST RESULTS (STRATIFIED MODEL)")
print(f"{'='*70}")

print(f"\nOverall Performance:")
print(f"  Accuracy:     {accuracy:.4f}")
print(f"  AUC:          {auc:.4f}")
print(f"  Precision:    {precision:.4f}")
print(f"  F1-Score:     {f1:.4f}")

print(f"\nClass-Specific Performance:")
print(f"  Sensitivity (find PDAC): {sensitivity:.4f} ({tp}/{tp+fn})")
print(f"  Specificity (find iCCA): {specificity:.4f} ({tn}/{tn+fp})")

print(f"\nConfusion Matrix:")
print(f"  TN={tn}, FP={fp}")
print(f"  FN={fn}, TP={tp}")
print(f"  Total iCCA samples: {tn+fn} (correctly identified: {tn})")
print(f"  Total PDAC samples: {tp+fp} (correctly identified: {tp})")

# ============================================================================
# Comparison to Original
# ============================================================================

print(f"\n{'='*70}")
print("COMPARISON: ORIGINAL vs STRATIFIED")
print(f"{'='*70}")

original_accuracy = 0.2487
original_sensitivity = 0.0955
original_specificity = 1.0000
original_auc = 0.9618

print(f"\nORIGINAL (Cohort-Based CV + Rank Normalization):")
print(f"  Accuracy:     {original_accuracy:.4f} (24.9%)")
print(f"  AUC:          {original_auc:.4f}")
print(f"  Sensitivity:  {original_sensitivity:.4f} ({int(original_sensitivity*157)}/{157})")
print(f"  Specificity:  {original_specificity:.4f} ({int(original_specificity*32)}/{32})")
print(f"  Problem: Predicts almost everything as iCCA")

print(f"\nSTRATIFIED (Stratified CV + Z-Score Normalization):")
print(f"  Accuracy:     {accuracy:.4f} ({100*accuracy:.1f}%)")
print(f"  AUC:          {auc:.4f}")
print(f"  Sensitivity:  {sensitivity:.4f} ({tp}/{tp+fn})")
print(f"  Specificity:  {specificity:.4f} ({tn}/{tn+fp})")

print(f"\nIMPROVEMENT:")
print(f"  Accuracy:     {accuracy - original_accuracy:+.4f} ({100*(accuracy-original_accuracy)/original_accuracy:+.1f}%)")
print(f"  Sensitivity:  {sensitivity - original_sensitivity:+.4f}")
print(f"  Specificity:  {specificity - original_specificity:+.4f}")
print(f"  AUC:          {auc - original_auc:+.4f}")

# ============================================================================
# Prediction Distribution
# ============================================================================

print(f"\n{'='*70}")
print("PREDICTION DISTRIBUTION")
print(f"{'='*70}")

print(f"\nP(PDAC) on iCCA samples:")
icca_proba = y_pred_proba[y_tcga == 0]
print(f"  Mean: {icca_proba.mean():.4f}, Std: {icca_proba.std():.4f}")
print(f"  Min: {icca_proba.min():.4f}, Max: {icca_proba.max():.4f}")
print(f"  Median: {np.median(icca_proba):.4f}")
print(f"  Samples with P(PDAC) < 0.5: {sum(icca_proba < 0.5)}/{len(icca_proba)}")

print(f"\nP(PDAC) on PDAC samples:")
pdac_proba = y_pred_proba[y_tcga == 1]
print(f"  Mean: {pdac_proba.mean():.4f}, Std: {pdac_proba.std():.4f}")
print(f"  Min: {pdac_proba.min():.4f}, Max: {pdac_proba.max():.4f}")
print(f"  Median: {np.median(pdac_proba):.4f}")
print(f"  Samples with P(PDAC) ≥ 0.5: {sum(pdac_proba >= 0.5)}/{len(pdac_proba)}")

print(f"\nClass Separation:")
print(f"  Difference in means: {pdac_proba.mean() - icca_proba.mean():.4f}")
print(f"  Overlap (0.4 < P < 0.6): {sum((y_pred_proba >= 0.4) & (y_pred_proba <= 0.6))} samples")

# ============================================================================
# Detailed Classification Report
# ============================================================================

print(f"\n{'='*70}")
print("DETAILED CLASSIFICATION REPORT")
print(f"{'='*70}")
print(classification_report(y_tcga, y_pred, target_names=["iCCA", "PDAC"]))

# ============================================================================
# Save Results
# ============================================================================

print("\n[6] Saving results...")

results = {
    "accuracy": accuracy,
    "auc": auc,
    "sensitivity": sensitivity,
    "specificity": specificity,
    "precision": precision,
    "f1": f1,
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "n_samples": len(y_tcga),
    "n_icca": sum(y_tcga == 0),
    "n_pdac": sum(y_tcga == 1),
    "icca_proba_mean": float(icca_proba.mean()),
    "icca_proba_std": float(icca_proba.std()),
    "pdac_proba_mean": float(pdac_proba.mean()),
    "pdac_proba_std": float(pdac_proba.std()),
}

results_path = os.path.join(OUT_DIR, "tcga_validation_stratified.pkl")
with open(results_path, "wb") as f:
    pickle.dump(results, f)
print(f"[OK] Saved validation results -> {results_path}")

# Save predictions
predictions_df = pd.DataFrame({
    "sample_id": meta_tcga.index,
    "true_label": y_tcga,
    "predicted_label": y_pred,
    "p_pdac": y_pred_proba,
    "p_icca": 1 - y_pred_proba,
    "correct": y_pred == y_tcga,
})

pred_path = os.path.join(OUT_DIR, "tcga_predictions_stratified.csv")
predictions_df.to_csv(pred_path, index=False)
print(f"[OK] Saved predictions -> {pred_path}")

# ============================================================================
# Clinical Interpretation
# ============================================================================

print(f"\n{'='*70}")
print("CLINICAL INTERPRETATION")
print(f"{'='*70}")

if accuracy >= 0.6:
    status = "✅ GOOD - Acceptable for clinical support tool"
elif accuracy >= 0.5:
    status = "⚠️  MODERATE - Needs improvement"
else:
    status = "❌ POOR - Needs major revision"

print(f"\nAccuracy: {status}")

if sensitivity >= 0.8:
    sens_status = "✅ Excellent at finding PDAC cases"
elif sensitivity >= 0.6:
    sens_status = "⚠️  Moderate - may miss some PDAC"
else:
    sens_status = "❌ Poor sensitivity - high false negative risk"

print(f"Sensitivity: {sens_status}")

if specificity >= 0.8:
    spec_status = "✅ Excellent at confirming iCCA"
elif specificity >= 0.6:
    spec_status = "⚠️  Moderate - some iCCA misclassified"
else:
    spec_status = "❌ Poor specificity - unreliable"

print(f"Specificity: {spec_status}")

print(f"\nRECOMMENDATION:")
if accuracy >= 0.65 and sensitivity >= 0.7:
    print("✅ READY FOR PILOT: Accuracy and sensitivity meet clinical needs")
elif accuracy >= 0.6:
    print("⚠️  CONDITIONAL: Good accuracy but needs threshold tuning or sensitivity improvement")
else:
    print("❌ NOT READY: Needs Day 2 improvements (batch correction, feature selection)")

print("\n" + "=" * 70)
print("✅ STEP 4 COMPLETE: TCGA Validation Finished")
print("=" * 70)
