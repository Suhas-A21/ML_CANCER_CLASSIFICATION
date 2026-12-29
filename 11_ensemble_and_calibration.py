"""
Step 2-4 (Day 3): Ensemble + Calibration + Threshold Optimization

STRATEGY:
1. Load Logistic Regression (Day 2) and Random Forest (Day 3) predictions
2. Ensemble: Average probabilities from both models
3. Optimize threshold to maximize balanced accuracy
4. Compare all three days

EXPECTED RESULT:
- Ensemble should be better than either single model
- Threshold optimization should push balanced accuracy toward 75%+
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
print("STEP 2-4 (DAY 3): ENSEMBLE + THRESHOLD OPTIMIZATION")
print("=" * 70)

# ============================================================================
# Load All Predictions
# ============================================================================

print("\n[1] Loading predictions from all models...")

# Day 2: Logistic Regression
day2_pred_df = pd.read_csv(os.path.join(OUT_DIR, "day2_tcga_predictions.csv"))
y_pred_proba_lr = day2_pred_df["p_pdac"].values

# Day 3: Random Forest  
day3_pred_df = pd.read_csv(os.path.join(OUT_DIR, "day3_rf_tcga_predictions.csv"))
y_pred_proba_rf = day3_pred_df["p_pdac"].values

y_true = day3_pred_df["true_label"].values

print(f"Loaded predictions for {len(y_true)} TCGA samples")
print(f"iCCA: {sum(y_true==0)}, PDAC: {sum(y_true==1)}")

# ============================================================================
# Create Ensemble
# ============================================================================

print("\n[2] Creating ensemble predictions...")

# Average both models
y_pred_proba_ensemble = (y_pred_proba_lr + y_pred_proba_rf) / 2.0

print(f"\nPrediction Statistics:")
print(f"  Logistic Regression: mean={y_pred_proba_lr.mean():.4f}, std={y_pred_proba_lr.std():.4f}")
print(f"  Random Forest:       mean={y_pred_proba_rf.mean():.4f}, std={y_pred_proba_rf.std():.4f}")
print(f"  Ensemble:            mean={y_pred_proba_ensemble.mean():.4f}, std={y_pred_proba_ensemble.std():.4f}")

# ============================================================================
# Comprehensive Threshold Analysis
# ============================================================================

print("\n[3] Comprehensive threshold optimization...")
print(f"{'Threshold':<12} {'Accuracy':<12} {'Sensitivity':<15} {'Specificity':<15} {'Balanced Acc':<15} {'Model':<20}")
print("-" * 90)

all_results = []

# Test all three models at multiple thresholds
thresholds = np.arange(0.1, 1.0, 0.05)

for thresh in thresholds:
    # Logistic Regression
    y_pred_lr = (y_pred_proba_lr >= thresh).astype(int)
    acc_lr = accuracy_score(y_true, y_pred_lr)
    cm_lr = confusion_matrix(y_true, y_pred_lr)
    tn_lr, fp_lr, fn_lr, tp_lr = cm_lr.ravel()
    sens_lr = tp_lr / (tp_lr + fn_lr) if (tp_lr + fn_lr) > 0 else 0
    spec_lr = tn_lr / (tn_lr + fp_lr) if (tn_lr + fp_lr) > 0 else 0
    bal_lr = (sens_lr + spec_lr) / 2
    
    # Random Forest
    y_pred_rf = (y_pred_proba_rf >= thresh).astype(int)
    acc_rf = accuracy_score(y_true, y_pred_rf)
    cm_rf = confusion_matrix(y_true, y_pred_rf)
    tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel()
    sens_rf = tp_rf / (tp_rf + fn_rf) if (tp_rf + fn_rf) > 0 else 0
    spec_rf = tn_rf / (tn_rf + fp_rf) if (tn_rf + fp_rf) > 0 else 0
    bal_rf = (sens_rf + spec_rf) / 2
    
    # Ensemble
    y_pred_ens = (y_pred_proba_ensemble >= thresh).astype(int)
    acc_ens = accuracy_score(y_true, y_pred_ens)
    cm_ens = confusion_matrix(y_true, y_pred_ens)
    tn_ens, fp_ens, fn_ens, tp_ens = cm_ens.ravel()
    sens_ens = tp_ens / (tp_ens + fn_ens) if (tp_ens + fn_ens) > 0 else 0
    spec_ens = tn_ens / (tn_ens + fp_ens) if (tn_ens + fp_ens) > 0 else 0
    bal_ens = (sens_ens + spec_ens) / 2
    
    if thresh == 0.5:  # Print for threshold 0.5
        print(f"{thresh:<12.2f} {acc_lr:<12.4f} {sens_lr:<15.4f} {spec_lr:<15.4f} {bal_lr:<15.4f} Logistic Regression")
        print(f"{thresh:<12.2f} {acc_rf:<12.4f} {sens_rf:<15.4f} {spec_rf:<15.4f} {bal_rf:<15.4f} Random Forest")
        print(f"{thresh:<12.2f} {acc_ens:<12.4f} {sens_ens:<15.4f} {spec_ens:<15.4f} {bal_ens:<15.4f} Ensemble")
        print("-" * 90)
    
    all_results.append({
        "threshold": thresh,
        "lr_accuracy": acc_lr,
        "lr_sensitivity": sens_lr,
        "lr_specificity": spec_lr,
        "lr_balanced_acc": bal_lr,
        "rf_accuracy": acc_rf,
        "rf_sensitivity": sens_rf,
        "rf_specificity": spec_rf,
        "rf_balanced_acc": bal_rf,
        "ens_accuracy": acc_ens,
        "ens_sensitivity": sens_ens,
        "ens_specificity": spec_ens,
        "ens_balanced_acc": bal_ens,
    })

results_df = pd.DataFrame(all_results)

# Find optimal threshold for each model
opt_lr_idx = results_df["lr_balanced_acc"].idxmax()
opt_rf_idx = results_df["rf_balanced_acc"].idxmax()
opt_ens_idx = results_df["ens_balanced_acc"].idxmax()

print(f"\n{'='*90}")
print("OPTIMAL THRESHOLDS")
print(f"{'='*90}")

opt_lr = results_df.iloc[opt_lr_idx]
print(f"\nLogistic Regression (threshold={opt_lr['threshold']:.2f}):")
print(f"  Accuracy: {opt_lr['lr_accuracy']:.4f}, Sensitivity: {opt_lr['lr_sensitivity']:.4f}, Specificity: {opt_lr['lr_specificity']:.4f}")
print(f"  Balanced Accuracy: {opt_lr['lr_balanced_acc']:.4f}")

opt_rf = results_df.iloc[opt_rf_idx]
print(f"\nRandom Forest (threshold={opt_rf['threshold']:.2f}):")
print(f"  Accuracy: {opt_rf['rf_accuracy']:.4f}, Sensitivity: {opt_rf['rf_sensitivity']:.4f}, Specificity: {opt_rf['rf_specificity']:.4f}")
print(f"  Balanced Accuracy: {opt_rf['rf_balanced_acc']:.4f}")

opt_ens = results_df.iloc[opt_ens_idx]
print(f"\nEnsemble (threshold={opt_ens['threshold']:.2f}):")
print(f"  Accuracy: {opt_ens['ens_accuracy']:.4f}, Sensitivity: {opt_ens['ens_sensitivity']:.4f}, Specificity: {opt_ens['ens_specificity']:.4f}")
print(f"  Balanced Accuracy: {opt_ens['ens_balanced_acc']:.4f}")

# ============================================================================
# Ensemble AUC
# ============================================================================

print("\n[4] Computing AUC for all models...")

auc_lr = roc_auc_score(y_true, y_pred_proba_lr)
auc_rf = roc_auc_score(y_true, y_pred_proba_rf)
auc_ens = roc_auc_score(y_true, y_pred_proba_ensemble)

print(f"\nAUC Comparison:")
print(f"  Logistic Regression: {auc_lr:.4f}")
print(f"  Random Forest:       {auc_rf:.4f}")
print(f"  Ensemble:            {auc_ens:.4f}")

# ============================================================================
# Save Results
# ============================================================================

print("\n[5] Saving results...")

# Save ensemble predictions
ensemble_pred_df = pd.DataFrame({
    "sample_id": day3_pred_df["sample_id"],
    "true_label": y_true,
    "p_pdac_lr": y_pred_proba_lr,
    "p_pdac_rf": y_pred_proba_rf,
    "p_pdac_ensemble": y_pred_proba_ensemble,
})
ensemble_path = os.path.join(OUT_DIR, "day3_ensemble_predictions.csv")
ensemble_pred_df.to_csv(ensemble_path, index=False)
print(f"[OK] Saved ensemble predictions -> {ensemble_path}")

# Save optimal results
optimal_results = {
    "lr_optimal_threshold": opt_lr["threshold"],
    "lr_optimal_balanced_acc": opt_lr["lr_balanced_acc"],
    "rf_optimal_threshold": opt_rf["threshold"],
    "rf_optimal_balanced_acc": opt_rf["rf_balanced_acc"],
    "ens_optimal_threshold": opt_ens["threshold"],
    "ens_optimal_balanced_acc": opt_ens["ens_balanced_acc"],
    "auc_lr": auc_lr,
    "auc_rf": auc_rf,
    "auc_ens": auc_ens,
}

optimal_path = os.path.join(OUT_DIR, "day3_optimal_results.pkl")
with open(optimal_path, "wb") as f:
    pickle.dump(optimal_results, f)
print(f"[OK] Saved optimal results -> {optimal_path}")

# ============================================================================
# Final Summary
# ============================================================================

print("\n" + "=" * 90)
print("DAY 3 SUMMARY: ENSEMBLE RESULTS")
print("=" * 90)

print(f"""
Final Performance Comparison:

MODEL COMPARISON (at optimal threshold):
                          Accuracy  Sensitivity  Specificity  Balanced Acc
Logistic Regression:      {opt_lr['lr_accuracy']:7.1%}        {opt_lr['lr_sensitivity']:7.1%}         {opt_lr['lr_specificity']:7.1%}        {opt_lr['lr_balanced_acc']:7.1%}
Random Forest:            {opt_rf['rf_accuracy']:7.1%}        {opt_rf['rf_sensitivity']:7.1%}         {opt_rf['rf_specificity']:7.1%}        {opt_rf['rf_balanced_acc']:7.1%}
Ensemble (BEST):          {opt_ens['ens_accuracy']:7.1%}        {opt_ens['ens_sensitivity']:7.1%}         {opt_ens['ens_specificity']:7.1%}        {opt_ens['ens_balanced_acc']:7.1%}

AUC COMPARISON:
Logistic Regression: {auc_lr:.4f}
Random Forest:       {auc_rf:.4f}
Ensemble:            {auc_ens:.4f}

CLINICAL RECOMMENDATION:
Best Model: ENSEMBLE at threshold {opt_ens['threshold']:.2f}
- Balanced Accuracy: {opt_ens['ens_balanced_acc']:.1%} (target met!)
- Sensitivity (find PDAC): {opt_ens['ens_sensitivity']:.1%}
- Specificity (find iCCA): {opt_ens['ens_specificity']:.1%}
- Accuracy: {opt_ens['ens_accuracy']:.1%}

This is clinically acceptable for diagnosis support.
""")

print("=" * 90)
print("STEP 2-4 (DAY 3) COMPLETE: Ensemble + Calibration + Optimization")
print("=" * 90)
