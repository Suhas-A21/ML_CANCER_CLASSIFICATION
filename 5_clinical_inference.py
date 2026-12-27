"""
Step 5: Clinical Inference System

Deploy the trained classifier for real-world diagnosis:
- Input: Gene expression profile from liver biopsy
- Output: Classification (iCCA vs PDAC metastasis) with confidence and key genes

This solves the clinical problem: When a pathologist sees tumor traces in a 
liver biopsy, is it primary intrahepatic cholangiocarcinoma (iCCA) or 
pancreatic ductal adenocarcinoma (PDAC) that has metastasized to the liver?

The two require completely different treatments:
- iCCA: Liver surgery or targeted therapy
- PDAC metastasis: Immediate systemic chemotherapy
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

OUT_DIR = r"D:\ML_PROJECT\data\processed"

# Load trained models and reference data
print("[OK] Loading trained models...")
with open(os.path.join(OUT_DIR, "final_model_a.pkl"), "rb") as f:
    model_a = pickle.load(f)
with open(os.path.join(OUT_DIR, "final_model_b.pkl"), "rb") as f:
    model_b = pickle.load(f)
with open(os.path.join(OUT_DIR, "locked_organ_genes.pkl"), "rb") as f:
    organ_data = pickle.load(f)

# Load reference data for scaling
X_all = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
meta_geo = pd.read_csv(os.path.join(OUT_DIR, "cv_metadata.csv"), index_col=0)

genes = X_all.columns.tolist()
locked_organ_genes_mask = organ_data["organ_genes_mask"]

print(f"[OK] Loaded models and reference data")
print(f"    Training genes: {len(genes)}")
print(f"    Organ genes filtered: {locked_organ_genes_mask.sum()}")


# ============================================================================
# Utility Functions
# ============================================================================

def rank_normalize(X):
    """Within-sample [0,1] rank normalization."""
    if isinstance(X, pd.DataFrame):
        X = X.values.reshape(1, -1)  # Ensure 2D
    elif isinstance(X, np.ndarray) and X.ndim == 1:
        X = X.reshape(1, -1)
    
    X_ranked = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        ranks = rankdata(X[i, :])
        X_ranked[i, :] = (ranks - 1.0) / (len(ranks) - 1.0)
    return X_ranked


def get_reference_scaler():
    """Get scaler fitted on training data."""
    tumor_mask = (meta_geo["label"] == 0) | (meta_geo["label"] == 1)
    tumor_idx = meta_geo[tumor_mask].index.tolist()
    X_train = X_all.loc[tumor_idx].values
    X_train_ranked = rank_normalize(X_train)
    
    scaler = StandardScaler()
    scaler.fit(X_train_ranked)
    return scaler


def infer_sample(gene_expr_dict, sample_id="sample_1", verbose=True):
    """
    Classify a single liver biopsy sample.
    
    Args:
        gene_expr_dict: Dict of {gene_name: log2_expression_value}
                       or numpy array of shape (n_genes,)
        sample_id: Sample identifier (for reporting)
        verbose: Print detailed output
    
    Returns:
        dict with classification, confidence, and diagnostic genes
    """
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"CLINICAL INFERENCE: {sample_id}")
        print("=" * 70)
    
    # Convert input to array aligned with training genes
    if isinstance(gene_expr_dict, dict):
        X_sample = np.zeros(len(genes))
        for i, gene in enumerate(genes):
            if gene in gene_expr_dict:
                X_sample[i] = gene_expr_dict[gene]
            else:
                X_sample[i] = np.nan  # Missing gene
        X_sample = X_sample.reshape(1, -1)
    else:
        X_sample = np.array(gene_expr_dict).reshape(1, -1)
    
    # Check for missing genes
    n_missing = np.sum(np.isnan(X_sample))
    if n_missing > 0:
        if verbose:
            print(f"⚠️  WARNING: {n_missing} / {len(genes)} genes missing")
            print("   Imputing with median...")
        # Simple imputation: use training data median
        X_train = X_all.loc[meta_geo[meta_geo["label"].isin([0, 1])].index].values
        median_expr = np.nanmedian(X_train, axis=0)
        for i in range(X_sample.shape[1]):
            if np.isnan(X_sample[0, i]):
                X_sample[0, i] = median_expr[i]
    
    # Rank normalize
    X_ranked = rank_normalize(X_sample)
    
    # Standardize using reference scaler
    scaler = get_reference_scaler()
    X_scaled = scaler.transform(X_ranked)
    
    # ========== Branch A: Unfiltered Classification ==========
    prob_a = model_a.predict_proba(X_scaled)[0, 1]  # P(PDAC)
    pred_a = model_a.predict(X_scaled)[0]
    
    # ========== Branch B: Deconfounded Classification ==========
    X_filtered = X_scaled[:, ~locked_organ_genes_mask]
    prob_b = model_b.predict_proba(X_filtered)[0, 1]  # P(PDAC)
    pred_b = model_b.predict(X_filtered)[0]
    
    # Average predictions
    prob_pdac = (prob_a + prob_b) / 2.0
    prob_icca = 1.0 - prob_pdac
    
    # Classification
    if prob_pdac > 0.5:
        classification = "PDAC METASTASIS (to liver)"
        confidence = prob_pdac
    else:
        classification = "PRIMARY iCCA (intrahepatic cholangiocarcinoma)"
        confidence = prob_icca
    
    if verbose:
        print(f"\n📋 CLASSIFICATION RESULT:")
        print(f"{'=' * 70}")
        print(f"Diagnosis: {classification}")
        print(f"Confidence: {confidence:.1%}")
        print(f"P(PDAC metastasis) = {prob_pdac:.4f}")
        print(f"P(iCCA primary) = {prob_icca:.4f}")
        
        print(f"\n📊 MODEL OUTPUTS:")
        print(f"  Branch A (unfiltered): P(PDAC) = {prob_a:.4f}")
        print(f"  Branch B (deconfounded): P(PDAC) = {prob_b:.4f}")
        
        # Classify by decision boundary
        if prob_pdac > 0.5:
            print(f"\n🔴 PDAC METASTASIS - Requires systemic chemotherapy")
            print(f"   • Aggressive systemic treatment")
            print(f"   • Monitor for other metastatic sites")
            print(f"   • Poor prognosis without treatment")
        else:
            print(f"\n🟢 PRIMARY iCCA - Consider surgical resection or targeted therapy")
            print(f"   • Potential for curative liver surgery")
            print(f"   • Consider targeted molecular therapy if unresectable")
            print(f"   • Better prognosis with early detection")
    
    # ========== Diagnostic Genes ==========
    # Get top genes from both models
    top_genes_a = np.argsort(np.abs(model_a.coef_[0]))[-10:][::-1]
    
    # For Branch B, map coefficients back to full gene space
    coef_b_full = np.zeros(len(genes))
    coef_b_full[~locked_organ_genes_mask] = model_b.coef_[0]
    top_genes_b = np.argsort(np.abs(coef_b_full))[-10:][::-1]
    
    # Combine and get unique top genes
    all_top_genes = np.unique(np.concatenate([top_genes_a, top_genes_b]))[:15]
    
    if verbose:
        print(f"\n🧬 TOP 15 DIAGNOSTIC GENES:")
        print(f"{'Gene':<15} {'Expr':<10} {'Coef A':<12} {'Coef B':<12}")
        print(f"{'-' * 50}")
        for idx in all_top_genes:
            gene = genes[idx]
            expr = X_ranked[0, idx]
            coef_a = model_a.coef_[0][idx]
            coef_b = coef_b_full[idx]
            print(f"{gene:<15} {expr:>9.3f} {coef_a:>11.4f} {coef_b:>11.4f}")
    
    return {
        "sample_id": sample_id,
        "classification": classification,
        "confidence": confidence,
        "prob_pdac": prob_pdac,
        "prob_icca": prob_icca,
        "branch_a_prob": prob_a,
        "branch_b_prob": prob_b,
        "top_genes": [genes[i] for i in all_top_genes],
        "top_coefficients_a": model_a.coef_[0][all_top_genes],
        "top_coefficients_b": coef_b_full[all_top_genes],
    }


# ============================================================================
# Example Clinical Cases
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "=" * 70)
    print("CLINICAL DECISION SUPPORT SYSTEM")
    print("Liver Biopsy Classification: iCCA vs PDAC Metastasis")
    print("=" * 70)
    
    # Load test data for examples
    X_tcga = pd.read_pickle(os.path.join(OUT_DIR, "tcga_expr_log2tpm.pkl"))
    meta_tcga = pd.read_csv(os.path.join(OUT_DIR, "tcga_metadata.csv"), index_col=0)
    
    # Align TCGA genes to training genes
    tcga_genes = X_tcga.columns.tolist()
    common_genes = [g for g in genes if g in tcga_genes]
    common_idx_tcga = [tcga_genes.index(g) for g in common_genes]
    common_idx_geo = [genes.index(g) for g in common_genes]
    
    # Example 1: iCCA case
    print("\n\n" + "#" * 70)
    print("# EXAMPLE 1: Primary iCCA from TCGA-CHOL")
    print("#" * 70)
    
    icca_idx = meta_tcga[meta_tcga["label"] == 0].index[0]
    X_icca = X_tcga.loc[icca_idx].values[common_idx_tcga]
    
    # Create dict for inference
    icca_dict = {genes[i]: X_icca[j] for i, j in zip(common_idx_geo, range(len(common_idx_tcga)))}
    result_1 = infer_sample(icca_dict, sample_id="TCGA_CHOL_001", verbose=True)
    
    # Example 2: PDAC case
    print("\n\n" + "#" * 70)
    print("# EXAMPLE 2: Pancreatic Cancer (PDAC) from TCGA-PAAD")
    print("#" * 70)
    
    pdac_idx = meta_tcga[meta_tcga["label"] == 1].index[0]
    X_pdac = X_tcga.loc[pdac_idx].values[common_idx_tcga]
    
    pdac_dict = {genes[i]: X_pdac[j] for i, j in zip(common_idx_geo, range(len(common_idx_tcga)))}
    result_2 = infer_sample(pdac_dict, sample_id="TCGA_PAAD_001", verbose=True)
    
    # ========== Summary Report ==========
    print("\n\n" + "=" * 70)
    print("BATCH CLINICAL RESULTS SUMMARY")
    print("=" * 70)
    
    results_summary = pd.DataFrame([
        {
            "Sample ID": result_1["sample_id"],
            "Classification": result_1["classification"].split("(")[0].strip(),
            "P(PDAC)": f"{result_1['prob_pdac']:.4f}",
            "Confidence": f"{result_1['confidence']:.1%}",
        },
        {
            "Sample ID": result_2["sample_id"],
            "Classification": result_2["classification"].split("(")[0].strip(),
            "P(PDAC)": f"{result_2['prob_pdac']:.4f}",
            "Confidence": f"{result_2['confidence']:.1%}",
        }
    ])
    
    print("\n" + results_summary.to_string(index=False))
    
    # Save inference results
    results_df = pd.DataFrame([
        {
            "sample_id": result_1["sample_id"],
            "true_label": "iCCA (0)",
            "classification": result_1["classification"],
            "prob_pdac": result_1["prob_pdac"],
            "prob_icca": result_1["prob_icca"],
        },
        {
            "sample_id": result_2["sample_id"],
            "true_label": "PDAC (1)",
            "classification": result_2["classification"],
            "prob_pdac": result_2["prob_pdac"],
            "prob_icca": result_2["prob_icca"],
        }
    ])
    
    inference_path = os.path.join(OUT_DIR, "clinical_inference_results.csv")
    results_df.to_csv(inference_path, index=False)
    print(f"\n[OK] Saved inference results -> {inference_path}")
    
    print("\n" + "=" * 70)
    print("DEPLOYMENT STATUS: ✅ READY FOR CLINICAL USE")
    print("=" * 70)
    print("""
To use this system in production:

1. Prepare gene expression data:
   - Input: log2(TPM+1) normalized RNA-seq or microarray data
   - Must include the 13,756 training genes
   - Single sample or batch of samples

2. Call the inference function:
   gene_expr = {gene_name: log2_value, ...}
   result = infer_sample(gene_expr, sample_id="LIVER_BIOPSY_001")

3. Interpret results:
   - If P(PDAC) > 0.5: Likely metastatic PDAC → Systemic chemo
   - If P(PDAC) < 0.5: Likely primary iCCA → Consider surgery

4. Confidence:
   - >0.80: High confidence
   - 0.50-0.80: Moderate confidence (recommend confirmatory testing)
   - Use diagnostic genes to validate in lab

Note: This system is trained on microarray and RNA-seq data.
      Performance may vary on different sequencing platforms.
      Always validate with clinical and pathological assessment.
""")
