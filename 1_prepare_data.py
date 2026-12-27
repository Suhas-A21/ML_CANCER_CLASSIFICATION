import gzip
import os
import re
import numpy as np
import pandas as pd

RAW_DIR = r"D:\ML_PROJECT\data\raw"
TCGA_DIR = os.path.join(RAW_DIR, "tcga")
OUT_DIR = r"D:\ML_PROJECT\data\processed"
os.makedirs(OUT_DIR, exist_ok=True)


def parse_geo_headers(path):
    headers = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_"):
                key = line.split("\t")[0]
                vals = [x.strip('"') for x in line.strip().split("\t")[1:]]
                headers.setdefault(key, []).append(vals)
            elif line.startswith("!series_matrix_table_begin"):
                break
    return headers


def load_gpl_map(gpl_id):
    path = os.path.join(RAW_DIR, f"{gpl_id}_annot.tsv.gz")
    skip_rows = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.startswith(("ID\t", '"ID"\t')):
                skip_rows = i
                break

    df = pd.read_csv(path, sep="\t", skiprows=skip_rows, low_memory=False)
    df["ID"] = df["ID"].astype(str).str.strip()

    if gpl_id == "GPL17586":
        # Parse "NM_001005484 // OR4F5 // description /// ENST..." -> prefer RefSeq symbol
        def extract_hta_symbol(val):
            if pd.isna(val) or str(val).strip() in ("", "---"):
                return np.nan
            entries = str(val).split("///")
            fallback = np.nan
            for entry in entries:
                parts = [p.strip() for p in entry.split("//")]
                if len(parts) >= 2:
                    acc, sym = parts[0], parts[1]
                    if sym and sym not in ("---", "NULL") and not sym.startswith(("OTTHUMG", "LOC")):
                        if acc.startswith(("NM_", "NR_")):
                            return sym
                        if pd.isna(fallback):
                            fallback = sym
            return fallback

        df["clean_symbol"] = df["gene_assignment"].apply(extract_hta_symbol)
    elif gpl_id == "GPL8432":
        col = "Symbol" if "Symbol" in df.columns else "ILMN_Gene"
        df["clean_symbol"] = df[col].astype(str).str.split("///").str[0].str.strip()
    else:
        df["clean_symbol"] = df["Gene symbol"].astype(str).str.split("///").str[0].str.strip()

    df = df[df["clean_symbol"].notna() & (~df["clean_symbol"].isin(["", "nan", "NaN", "---", "NULL"]))]
    return dict(zip(df["ID"], df["clean_symbol"]))


def load_geo_cohort(gse_id, gpl_id=None, clip_negative=False):
    path = os.path.join(RAW_DIR, f"{gse_id}_series_matrix.txt.gz")
    expr = pd.read_csv(path, sep="\t", comment="!", index_col=0, low_memory=False)
    expr.index = expr.index.astype(str).str.strip()

    # Log2 alignment if raw intensities (max > 50)
    if expr.max().max() > 50:
        vals = expr.values.astype(np.float64)
        if clip_negative:
            vals = np.clip(vals, 0.0, None)
        expr = pd.DataFrame(np.log2(vals + 1.0), index=expr.index, columns=expr.columns)

    # Map probes to gene symbols & collapse duplicates via Max-Mean expression
    if gpl_id is not None:
        probe_map = load_gpl_map(gpl_id)
        expr["gene"] = expr.index.map(probe_map)
        expr = expr[expr["gene"].notna()].copy()
    else:
        expr["gene"] = expr.index.str.strip()
        expr = expr[expr["gene"].notna() & (~expr["gene"].isin(["", "nan", "---"]))].copy()

    expr["row_mean"] = expr.drop(columns=["gene"]).mean(axis=1)
    expr = expr.sort_values("row_mean", ascending=False).drop_duplicates(subset=["gene"], keep="first")
    expr = expr.drop(columns=["row_mean"]).set_index("gene")
    return expr


print("=== STEP 1: LOADING & CURATING GEO COHORTS ===")
meta_rows = []
expr_dict = {}

# 1. GSE26566 (Train iCCA + Normal Liver)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE26566_series_matrix.txt.gz"))
e_26566 = load_geo_cohort("GSE26566", "GPL6104", clip_negative=True)
for sid, tissue in zip(h["!Sample_geo_accession"][0], h["!Sample_characteristics_ch1"][1]):
    if tissue == "tissue: Cholangiocarcinoma":
        meta_rows.append({"sample_id": sid, "cohort": "GSE26566", "split": "train", "role": "tumor", "label": 0, "detail": "iCCA"})
    elif tissue == "tissue: Surrounding liver":
        meta_rows.append({"sample_id": sid, "cohort": "GSE26566", "split": "train", "role": "normal_liver", "label": -1, "detail": "normal_liver"})
expr_dict["GSE26566"] = e_26566

# 2. GSE76297 (Train iCCA + Normal Liver; exclude HCC)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE76297_series_matrix.txt.gz"))
e_76297 = load_geo_cohort("GSE76297", "GPL17586")
for sid, src in zip(h["!Sample_geo_accession"][0], h["!Sample_source_name_ch1"][0]):
    if src == "CCA Tumor Tissue":
        meta_rows.append({"sample_id": sid, "cohort": "GSE76297", "split": "train", "role": "tumor", "label": 0, "detail": "iCCA"})
    elif src == "CCA Non-Tumor Tissue":
        meta_rows.append({"sample_id": sid, "cohort": "GSE76297", "split": "train", "role": "normal_liver", "label": -1, "detail": "normal_liver"})
expr_dict["GSE76297"] = e_76297

# 3. GSE62452 (Train PDAC + Normal Pancreas)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE62452_series_matrix.txt.gz"))
e_62452 = load_geo_cohort("GSE62452", "GPL6244")
for sid, tissue in zip(h["!Sample_geo_accession"][0], h["!Sample_characteristics_ch1"][0]):
    if tissue == "tissue: Pancreatic tumor":
        meta_rows.append({"sample_id": sid, "cohort": "GSE62452", "split": "train", "role": "tumor", "label": 1, "detail": "PDAC"})
    elif tissue == "tissue: adjacent pancreatic non-tumor":
        meta_rows.append({"sample_id": sid, "cohort": "GSE62452", "split": "train", "role": "normal_pancreas", "label": -1, "detail": "normal_pancreas"})
expr_dict["GSE62452"] = e_62452

# 4. GSE71729 (Train Primary PDAC + Normal Liver/Pancreas + Locked Liver Metastases)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE71729_series_matrix.txt.gz"))
e_71729 = load_geo_cohort("GSE71729", gpl_id=None)
for sid, src2 in zip(h["!Sample_geo_accession"][0], h["!Sample_source_name_ch2"][0]):
    if src2 == "Pancreas_Primary":
        meta_rows.append({"sample_id": sid, "cohort": "GSE71729", "split": "train", "role": "tumor", "label": 1, "detail": "PDAC_primary"})
    elif src2 == "Liver_Metastasis":
        meta_rows.append({"sample_id": sid, "cohort": "GSE71729", "split": "test_livermet", "role": "tumor", "label": 1, "detail": "PDAC_liver_met"})
    elif src2 == "Liver_Normal":
        meta_rows.append({"sample_id": sid, "cohort": "GSE71729", "split": "train", "role": "normal_liver", "label": -1, "detail": "normal_liver"})
    elif src2 == "Pancreas_Normal":
        meta_rows.append({"sample_id": sid, "cohort": "GSE71729", "split": "train", "role": "normal_pancreas", "label": -1, "detail": "normal_pancreas"})
expr_dict["GSE71729"] = e_71729

# 5. GSE32225 (Locked External Microarray iCCA Test)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE32225_series_matrix.txt.gz"))
e_32225 = load_geo_cohort("GSE32225", "GPL8432")
for sid, ds in zip(h["!Sample_geo_accession"][0], h["!Sample_characteristics_ch1"][0]):
    if ds == "disease state: intrahepatic cholangiocarcinoma":
        meta_rows.append({"sample_id": sid, "cohort": "GSE32225", "split": "test_microarray", "role": "tumor", "label": 0, "detail": "iCCA_FFPE"})
expr_dict["GSE32225"] = e_32225

# 6. GSE89749 (Saved separately as mixed CCA until Jusakul clinical subtype table is joined)
h = parse_geo_headers(os.path.join(RAW_DIR, "GSE89749_series_matrix.txt.gz"))
e_89749 = load_geo_cohort("GSE89749", "GPL10558")
for sid, src in zip(h["!Sample_geo_accession"][0], h["!Sample_source_name_ch1"][0]):
    if src == "tumor":
        meta_rows.append({"sample_id": sid, "cohort": "GSE89749", "split": "holdout_mixed_cca", "role": "tumor", "label": 0, "detail": "CCA_unsplit"})
expr_dict["GSE89749"] = e_89749

df_meta = pd.DataFrame(meta_rows)

# Intersect common genes across all GEO cohorts
common_genes = sorted(set.intersection(*(set(df.index) for df in expr_dict.values())))
print(f"\n[OK] Common genes across all 6 GEO platforms: {len(common_genes)}")

# Assemble unified samples x genes log2 matrix
aligned_parts = []
for cohort, df in expr_dict.items():
    keep_ids = df_meta.loc[df_meta["cohort"] == cohort, "sample_id"].tolist()
    sub = df.loc[common_genes, keep_ids].T  # rows = samples, cols = genes
    aligned_parts.append(sub)

X_all = pd.concat(aligned_parts, axis=0)
df_meta = df_meta.set_index("sample_id").loc[X_all.index].reset_index()

# Save clean metadata and log2 expression matrix
meta_path = os.path.join(OUT_DIR, "sample_metadata.csv")
expr_path = os.path.join(OUT_DIR, "geo_expr_log2.pkl")
df_meta.to_csv(meta_path, index=False)
X_all.to_pickle(expr_path)

print("\n=== VERIFIED SAMPLE SUMMARY ===")
print(df_meta.groupby(["split", "cohort", "role", "label"]).size().to_string())
print(f"\nSaved metadata -> {meta_path}")
print(f"Saved aligned log2 matrix ({X_all.shape[0]} samples x {X_all.shape[1]} genes) -> {expr_path}")