"""
Step 2: Nested Cross-Validation Split Framework

Defines 6 outer CV folds to avoid data leakage:
  - Fold 1-4: Hold out single cohorts
  - Fold 5-6: Hold out all samples from one class (all iCCA or all PDAC)

Within each fold:
  - Training cohorts used to identify organ-background genes
  - Test fold held out for evaluation
  - External tests (GSE71729 liver mets, GSE32225, TCGA) never touched

Output:
  - cv_splits.pkl: Dict mapping fold_id -> {train_idx, test_idx, train_cohorts, test_cohort}
  - cv_metadata.csv: Annotated split assignments
"""

import os
import pickle
import sys

# Try to import pandas; install if missing
try:
    import pandas as pd
except ImportError:
    print("Installing pandas...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "scikit-learn", "numpy"])
    import pandas as pd

import numpy as np
from pathlib import Path

RAW_DIR = r"D:\ML_PROJECT\data\raw"
OUT_DIR = r"D:\ML_PROJECT\data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

# Load metadata
meta = pd.read_csv(os.path.join(OUT_DIR, "sample_metadata.csv"))
meta = meta.set_index(meta.columns[0])  # Set first column as index (sample_id)
meta.index.name = "sample_id"
print(f"[OK] Loaded {len(meta)} training samples from metadata")

# Verify split structure
print("\n=== SAMPLE COMPOSITION ===")
print(meta.groupby(["split", "cohort", "role"]).size())

# Filter to training data only (lock out external tests)
train_meta = meta[meta["split"] == "train"].copy()
print(f"\n[OK] Training samples (split='train'): {len(train_meta)}")

# Verify we have matched normals for each cohort
print("\n=== MATCHED NORMAL TISSUE AVAILABILITY ===")
for cohort in train_meta["cohort"].unique():
    cohort_df = train_meta[train_meta["cohort"] == cohort]
    print(f"\n{cohort}:")
    for role in ["tumor", "normal_liver", "normal_pancreas"]:
        count = len(cohort_df[cohort_df["role"] == role])
        if count > 0:
            print(f"  {role}: {count}")


# ============================================================================
# Define 6 Outer CV Folds
# ============================================================================

cv_splits = {}

# Fold 1: Hold out GSE26566 (iCCA + liver normal)
fold_1_test = train_meta[train_meta["cohort"] == "GSE26566"].index.tolist()
fold_1_train = train_meta[~train_meta.index.isin(fold_1_test)].index.tolist()
cv_splits["fold_1"] = {
    "fold_id": 1,
    "test_cohorts": ["GSE26566"],
    "train_cohorts": ["GSE76297", "GSE62452", "GSE71729"],
    "train_idx": fold_1_train,
    "test_idx": fold_1_test,
}

# Fold 2: Hold out GSE76297 (iCCA + liver normal)
fold_2_test = train_meta[train_meta["cohort"] == "GSE76297"].index.tolist()
fold_2_train = train_meta[~train_meta.index.isin(fold_2_test)].index.tolist()
cv_splits["fold_2"] = {
    "fold_id": 2,
    "test_cohorts": ["GSE76297"],
    "train_cohorts": ["GSE26566", "GSE62452", "GSE71729"],
    "train_idx": fold_2_train,
    "test_idx": fold_2_test,
}

# Fold 3: Hold out GSE62452 (PDAC + pancreas normal)
fold_3_test = train_meta[train_meta["cohort"] == "GSE62452"].index.tolist()
fold_3_train = train_meta[~train_meta.index.isin(fold_3_test)].index.tolist()
cv_splits["fold_3"] = {
    "fold_id": 3,
    "test_cohorts": ["GSE62452"],
    "train_cohorts": ["GSE26566", "GSE76297", "GSE71729"],
    "train_idx": fold_3_train,
    "test_idx": fold_3_test,
}

# Fold 4: Hold out GSE71729 primary PDAC only (keep normals in training)
fold_4_test = train_meta[
    (train_meta["cohort"] == "GSE71729") & 
    (train_meta["detail"] == "PDAC_primary")
].index.tolist()
fold_4_train = train_meta[~train_meta.index.isin(fold_4_test)].index.tolist()
cv_splits["fold_4"] = {
    "fold_id": 4,
    "test_cohorts": ["GSE71729_primary"],
    "train_cohorts": ["GSE26566", "GSE76297", "GSE62452", "GSE71729_normals"],
    "train_idx": fold_4_train,
    "test_idx": fold_4_test,
}

# Fold 5: Hold out all iCCA (GSE26566 + GSE76297), train on all PDAC
all_icca = train_meta[train_meta["label"] == 0].index.tolist()
all_pdac_and_normals = train_meta[train_meta["label"] != 0].index.tolist()
cv_splits["fold_5"] = {
    "fold_id": 5,
    "test_cohorts": ["GSE26566", "GSE76297"],
    "train_cohorts": ["GSE62452", "GSE71729"],
    "train_idx": all_pdac_and_normals,
    "test_idx": all_icca,
}

# Fold 6: Hold out all PDAC (GSE62452 + GSE71729 primary), train on all iCCA + normals
all_pdac_primary = train_meta[
    (train_meta["cohort"].isin(["GSE62452", "GSE71729"])) &
    (train_meta["label"] == 1)
].index.tolist()
all_icca_and_normals = train_meta[~train_meta.index.isin(all_pdac_primary)].index.tolist()
cv_splits["fold_6"] = {
    "fold_id": 6,
    "test_cohorts": ["GSE62452", "GSE71729_primary"],
    "train_cohorts": ["GSE26566", "GSE76297"],
    "train_idx": all_icca_and_normals,
    "test_idx": all_pdac_primary,
}


# ============================================================================
# Validate Folds
# ============================================================================

print("\n=== CROSS-VALIDATION FOLD STRUCTURE ===\n")
for fold_key, fold_dict in cv_splits.items():
    fold_id = fold_dict["fold_id"]
    train_idx = fold_dict["train_idx"]
    test_idx = fold_dict["test_idx"]
    
    # Get metadata for this fold
    fold_train_meta = train_meta.loc[train_idx]
    fold_test_meta = train_meta.loc[test_idx]
    
    print(f"Fold {fold_id}:")
    print(f"  Test cohorts: {', '.join(fold_dict['test_cohorts'])}")
    print(f"  Train samples: {len(train_idx)} (iCCA={len(fold_train_meta[fold_train_meta['label']==0])}, PDAC={len(fold_train_meta[fold_train_meta['label']==1])})")
    print(f"  Test samples:  {len(test_idx)} (iCCA={len(fold_test_meta[fold_test_meta['label']==0])}, PDAC={len(fold_test_meta[fold_test_meta['label']==1])})")
    
    # Verify no data leakage: test fold should not appear in training
    assert len(set(train_idx).intersection(set(test_idx))) == 0, f"Fold {fold_id}: Data leakage detected!"
    
    # Verify all training data is accounted for
    assert len(set(train_idx).union(set(test_idx))) == len(train_meta), f"Fold {fold_id}: Not all training data accounted for!"
    
    # Verify matched normals exist in training for deconfounding
    train_roles = fold_train_meta["role"].unique()
    if fold_id <= 4:
        # Single cohort holdout: verify we have both organ normals for filtering
        if any("iCCA" in str(d) for d in fold_dict["test_cohorts"]):
            # Holding out iCCA, should have pancreas normal in training
            assert "normal_pancreas" in train_roles, f"Fold {fold_id}: No pancreas normal in training for deconfounding!"
        if any("PDAC" in str(d) for d in fold_dict["test_cohorts"]):
            # Holding out PDAC, should have liver normal in training
            assert "normal_liver" in train_roles, f"Fold {fold_id}: No liver normal in training for deconfounding!"
    
    print()


# ============================================================================
# Create Annotated CV Metadata
# ============================================================================

cv_meta = train_meta.copy()
cv_meta["cv_fold"] = -1  # Default: not assigned

for fold_key, fold_dict in cv_splits.items():
    fold_id = fold_dict["fold_id"]
    cv_meta.loc[fold_dict["test_idx"], "cv_fold"] = fold_id
    cv_meta.loc[fold_dict["train_idx"], "cv_fold"] = -fold_id  # Negative = training in that fold

# ============================================================================
# Create Annotated CV Metadata
# ============================================================================

cv_meta = train_meta.copy()
cv_meta["cv_test_fold"] = None  # Which fold is this sample a TEST in?
cv_meta["cv_train_folds"] = None  # Which folds is this sample TRAINING in?

for fold_key, fold_dict in cv_splits.items():
    fold_id = fold_dict["fold_id"]
    
    # Mark test assignments (a sample is in exactly one test fold)
    test_mask = cv_meta.index.isin(fold_dict["test_idx"])
    cv_meta.loc[test_mask, "cv_test_fold"] = fold_id
    
    # Mark training folds (a sample can train in multiple folds)
    for test_idx in fold_dict["test_idx"]:
        if test_idx in cv_meta.index and pd.isna(cv_meta.loc[test_idx, "cv_test_fold"]):
            cv_meta.loc[test_idx, "cv_train_folds"] = None
        elif test_idx not in cv_meta.index:
            pass
    
    # Simpler: just track which fold(s) each sample appears in
    for train_idx in fold_dict["train_idx"]:
        current = cv_meta.loc[train_idx, "cv_train_folds"]
        if pd.isna(current) or current is None:
            cv_meta.loc[train_idx, "cv_train_folds"] = str(fold_id)
        else:
            cv_meta.loc[train_idx, "cv_train_folds"] = current + "," + str(fold_id)

print("=== CV FOLD ASSIGNMENT ===")
print(f"Samples assigned to test folds:")
print(cv_meta["cv_test_fold"].value_counts().sort_index().to_string())
print(f"\nSamples assigned to train folds:")
print(f"All samples have train folds assigned: {cv_meta['cv_train_folds'].notna().all()}")

# Save outputs
splits_path = os.path.join(OUT_DIR, "cv_splits.pkl")
meta_path = os.path.join(OUT_DIR, "cv_metadata.csv")

with open(splits_path, "wb") as f:
    pickle.dump(cv_splits, f)
print(f"\n[OK] Saved CV fold structure -> {splits_path}")

cv_meta.to_csv(meta_path)
print(f"[OK] Saved annotated metadata -> {meta_path}")

print("\n=== FOLD USAGE GUIDE ===")
print("In Step 3 (deconfounding):")
print("  For each fold:")
print("    1. Load fold['train_idx'] and fold['test_idx']")
print("    2. Identify organ-background genes ONLY from fold['train_cohorts']")
print("    3. Apply 5-fold inner CV on fold['train_idx'] to tune hyperparameters")
print("    4. Evaluate on fold['test_idx']")
print("\nIn Step 4 (final model):")
print("  Fit one final model on ALL training data (cv_fold >= -1)")
print("  Lock in organ-gene list from all training data")
print("  Predict on external tests (never touched during training)")
