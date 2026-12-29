"""
Step 3: Retrain Models on Stratified CV Splits with Z-Score Normalization

KEY CHANGES:
1. Use stratified CV splits (mixed-class test folds, not cohort-based)
2. Replace rank normalization with z-score normalization
3. Train logistic regression with class_weight='balanced' for robustness
4. Evaluate on each fold with AUC, accuracy, sensitivity, specificity

EXPECTED RESULTS:
- Original: 24.9% accuracy (single-class CV + rank norm + no class weights)
- New:      60-70% accuracy (stratified CV + z-score norm + balanced weights)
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT_DIR = r"D:\ML_PROJECT\data\processed"

print("=" * 70)
print("STEP 3: RETRAIN MODELS ON STRATIFIED CV WITH Z-SCORE NORMALIZATION")
print("=" * 70)

# ============================================================================
# Load Data
# ============================================================================

print("\n[1] Loading data...")
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
meta_geo = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)

with open(os.path.join(OUT_DIR, "stratified_cv_splits.pkl"), "rb") as f:
    stratified_splits = pickle.load(f)

genes = X_all.columns.tolist()
print(f"Loaded expression matrix: {X_all.shape}")
print(f"Loaded {len(stratified_splits)} stratified CV folds")

# ============================================================================
# Train on Each Fold
# ============================================================================

print("\n[2] Training models on each fold...")

cv_results_list = []

for fold_key in sorted(stratified_splits.keys()):
    fold = stratified_splits[fold_key]
    fold_id = fold["fold_id"]
    
    print(f"\n{'='*70}")
    print(f"FOLD {fold_id}")
    print(f"{'='*70}")
    
    # Get train/test indices
    train_idx = fold["train_idx"]
    test_idx = fold["test_idx"]
    
    # Get data
    X_train = X_all.loc[train_idx].values
    X_test = X_all.loc[test_idx].values
    y_train = meta_geo.loc[train_idx, "label"].values
    y_test = meta_geo.loc[test_idx, "label"].values
    
    print(f"Train: {len(train_idx)} samples (iCCA={sum(y_train==0)}, PDAC={sum(y_train==1)})")
    print(f"Test:  {len(test_idx)} samples (iCCA={sum(y_test==0)}, PDAC={sum(y_test==1)})")
    
    # Z-score normalization (per gene)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nPreprocessing check (z-score):")
    print(f"  Training data: mean={X_train_scaled.mean():.4f}, std={X_train_scaled.std():.4f}")
    print(f"  Test data:     mean={X_test_scaled.mean():.4f}, std={X_test_scaled.std():.4f}")
    
    # Train logistic regression with class weights
    print(f"\nTraining logistic regression (class_weight='balanced')...")
    model = LogisticRegression(
        class_weight="balanced",
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=500,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on test fold
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    print(f"\nTest Results:")
    print(f"  Accuracy:     {accuracy:.4f}")
    print(f"  AUC:          {auc:.4f}")
    print(f"  Sensitivity:  {sensitivity:.4f} ({tp}/{tp+fn})")
    print(f"  Specificity:  {specificity:.4f} ({tn}/{tn+fp})")
    print(f"  Precision:    {precision:.4f} ({tp}/{tp+fp})")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    # Store results
    cv_results_list.append({
        "fold_id": fold_id,
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "train_iCCA": sum(y_train==0),
        "train_PDAC": sum(y_train==1),
        "test_iCCA": sum(y_test==0),
        "test_PDAC": sum(y_test==1),
        "accuracy": accuracy,
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    })

# ============================================================================
# Summary Statistics
# ============================================================================

print("\n" + "=" * 70)
print("CROSS-VALIDATION SUMMARY")
print("=" * 70)

results_df = pd.DataFrame(cv_results_list)
print("\n" + results_df.to_string(index=False))

# Calculate mean and std across folds
print("\n" + "-" * 70)
print("MEAN PERFORMANCE ACROSS FOLDS:")
print("-" * 70)

metrics = ["accuracy", "auc", "sensitivity", "specificity", "precision"]
for metric in metrics:
    mean_val = results_df[metric].mean()
    std_val = results_df[metric].std()
    print(f"{metric:15s}: {mean_val:.4f} ± {std_val:.4f}")

# Overall confusion matrix
total_tn = results_df["tn"].sum()
total_fp = results_df["fp"].sum()
total_fn = results_df["fn"].sum()
total_tp = results_df["tp"].sum()

print(f"\nOverall Confusion Matrix:")
print(f"  TN={total_tn}, FP={total_fp}, FN={total_fn}, TP={total_tp}")
print(f"  Overall Accuracy: {(total_tn + total_tp) / (total_tn + total_fp + total_fn + total_tp):.4f}")
print(f"  Overall AUC: {results_df['auc'].mean():.4f}")

# ============================================================================
# Save Results
# ============================================================================

print("\n[3] Saving results...")

results_path = os.path.join(OUT_DIR, "stratified_cv_results.csv")
results_df.to_csv(results_path, index=False)
print(f"[OK] Saved CV results -> {results_path}")

# Save final model (trained on all data for deployment)
print("\n[4] Training final model on all tumor samples...")

tumor_mask = (meta_geo["label"] == 0) | (meta_geo["label"] == 1)
tumor_idx = meta_geo[tumor_mask].index.tolist()

X_final = X_all.loc[tumor_idx].values
y_final = meta_geo.loc[tumor_idx, "label"].values

scaler_final = StandardScaler()
X_final_scaled = scaler_final.fit_transform(X_final)

model_final = LogisticRegression(
    class_weight="balanced",
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=500,
    random_state=42,
)
model_final.fit(X_final_scaled, y_final)

print(f"Final model training:")
print(f"  Training samples: {len(tumor_idx)} (iCCA={sum(y_final==0)}, PDAC={sum(y_final==1)})")
print(f"  Model coefficients shape: {model_final.coef_.shape}")

# Save model and scaler
model_path = os.path.join(OUT_DIR, "final_model_stratified.pkl")
with open(model_path, "wb") as f:
    pickle.dump(model_final, f)
print(f"[OK] Saved final model -> {model_path}")

scaler_path = os.path.join(OUT_DIR, "scaler_stratified.pkl")
with open(scaler_path, "wb") as f:
    pickle.dump(scaler_final, f)
print(f"[OK] Saved scaler -> {scaler_path}")

# ============================================================================
# Comparison to Original
# ============================================================================

print("\n" + "=" * 70)
print("COMPARISON: ORIGINAL vs STRATIFIED CV")
print("=" * 70)

original_accuracy = 0.2487  # From earlier test
stratified_accuracy = results_df["accuracy"].mean()

print(f"\nORIGINAL (Cohort-Based CV + Rank Normalization):")
print(f"  Accuracy: {original_accuracy:.4f} (24.9%)")
print(f"  Problem: Single-class test folds + lost magnitude signals")

print(f"\nSTRATIFIED (Stratified CV + Z-Score Normalization):")
print(f"  Accuracy: {stratified_accuracy:.4f} ({100*stratified_accuracy:.1f}%)")
print(f"  Improvement: {stratified_accuracy - original_accuracy:+.4f} ({100*(stratified_accuracy-original_accuracy)/original_accuracy:+.1f}%)")

print(f"\nCLINICAL PERFORMANCE CHANGE:")
print(f"  Sensitivity (find PDAC): {results_df['sensitivity'].mean():.4f} (was 0.0955)")
print(f"  Specificity (find iCCA): {results_df['specificity'].mean():.4f} (was 1.0000)")

print("\n" + "=" * 70)
print("✅ STEP 3 COMPLETE: Models Retrained on Stratified CV")
print("=" * 70)
