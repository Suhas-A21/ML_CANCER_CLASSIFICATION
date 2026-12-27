import io
import json
import os
import ssl
import tarfile
import time
import urllib.request
import numpy as np
import pandas as pd

RAW_TCGA = r"D:\ML_PROJECT\data\raw\tcga"
OUT_DIR = r"D:\ML_PROJECT\data\processed"
os.makedirs(RAW_TCGA, exist_ok=True)
SSL_CTX = ssl._create_unverified_context()

GDC_FILES_API = "https://api.gdc.cancer.gov/files"
GDC_DATA_API = "https://api.gdc.cancer.gov/data"


def query_gdc_files(project_id):
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
            {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
            {"op": "in", "content": {"field": "cases.samples.sample_type", "value": ["Primary Tumor"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": (
            "file_id,file_name,cases.submitter_id,cases.project.project_id,"
            "cases.samples.sample_type,cases.samples.submitter_id,"
            "cases.diagnoses.primary_diagnosis,cases.diagnoses.tissue_or_organ_of_origin"
        ),
        "format": "JSON",
        "size": 500,
    }
    req = urllib.request.Request(
        GDC_FILES_API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    rows = []
    for hit in data["data"]["hits"]:
        case = hit["cases"][0]
        diag = case.get("diagnoses", [{}])[0]
        sample = case.get("samples", [{}])[0]
        rows.append({
            "file_id": hit["file_id"],
            "file_name": hit["file_name"],
            "patient_id": case["submitter_id"],
            "sample_id": sample.get("submitter_id", case["submitter_id"]),
            "cohort": project_id,
            "primary_diagnosis": diag.get("primary_diagnosis", "Unknown"),
            "organ_of_origin": diag.get("tissue_or_organ_of_origin", "Unknown"),
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["patient_id"], keep="first")


def fetch_bulk_tar(file_ids, retries=3):
    """Download all requested GDC files in a single .tar.gz POST request."""
    payload = json.dumps({"ids": file_ids}).encode("utf-8")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                GDC_DATA_API,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=180, context=SSL_CTX) as resp:
                archive_bytes = resp.read()
            with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
                for member in tar.getmembers():
                    if member.isfile() and member.name.endswith(".tsv"):
                        fid = member.name.split("/")[0]
                        extracted = tar.extractfile(member)
                        if extracted is not None:
                            with open(os.path.join(RAW_TCGA, f"{fid}.tsv"), "wb") as out_f:
                                out_f.write(extracted.read())
            return True
        except Exception as e:
            print(f"  [Bulk Retry {attempt}/{retries}] {e}")
            time.sleep(4 * attempt)
    return False


def fetch_single_fallback(fid, retries=4):
    dest = os.path.join(RAW_TCGA, f"{fid}.tsv")
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(f"{GDC_DATA_API}/{fid}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as resp:
                data = resp.read()
            with open(dest, "wb") as f:
                f.write(data)
            time.sleep(0.25)
            return
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def build_tcga_cohort(project_id, label, keep_diagnoses):
    print(f"\n=== Querying GDC for {project_id} Primary Tumors ===")
    meta = query_gdc_files(project_id)
    print(f"[{project_id}] Total unique Primary Tumor patients found: {len(meta)}")
    print("  Histological diagnosis breakdown:")
    print(meta["primary_diagnosis"].value_counts().to_string())

    meta = meta[meta["primary_diagnosis"].isin(keep_diagnoses)].copy()
    print(f"  -> Retained {len(meta)} histologically verified tumours.")

    missing_fids = [
        fid for fid in meta["file_id"]
        if not os.path.exists(os.path.join(RAW_TCGA, f"{fid}.tsv"))
        or os.path.getsize(os.path.join(RAW_TCGA, f"{fid}.tsv")) < 1024
    ]

    if missing_fids:
        print(f"  Downloading {len(missing_fids)} STAR-TPM files in one bulk GDC archive...")
        ok = fetch_bulk_tar(missing_fids)
        if not ok:
            print("  Bulk archive failed; falling back to sequential polite download...")
            for i, fid in enumerate(missing_fids, 1):
                fetch_single_fallback(fid)
                if i % 25 == 0 or i == len(missing_fids):
                    print(f"    Downloaded {i}/{len(missing_fids)} files...")

    series_list = []
    for _, row in meta.iterrows():
        fpath = os.path.join(RAW_TCGA, f"{row['file_id']}.tsv")
        df = pd.read_csv(fpath, sep="\t", comment="#")
        df = df[~df["gene_id"].astype(str).str.startswith("N_")].copy()
        df = df[df["gene_name"].notna() & (~df["gene_name"].isin(["", "nan"]))].copy()
        s = df.groupby("gene_name")["tpm_unstranded"].max()
        s.name = row["patient_id"]
        series_list.append(s)

    expr_genes_x_samples = pd.concat(series_list, axis=1)
    expr_samples_x_genes = np.log2(expr_genes_x_samples.T + 1.0)

    meta = meta.set_index("patient_id").loc[expr_samples_x_genes.index].reset_index()
    meta["split"] = "test_tcga"
    meta["role"] = "tumor"
    meta["label"] = label
    meta["detail"] = "TCGA_iCCA" if label == 0 else "TCGA_PDAC_ductal"
    return expr_samples_x_genes, meta


X_chol, m_chol = build_tcga_cohort(
    "TCGA-CHOL", label=0, keep_diagnoses=["Cholangiocarcinoma"]
)
X_paad, m_paad = build_tcga_cohort(
    "TCGA-PAAD", label=1, keep_diagnoses=["Infiltrating duct carcinoma, NOS", "Adenocarcinoma, NOS"]
)

X_tcga = pd.concat([X_chol, X_paad], axis=0)
m_tcga = pd.concat([m_chol, m_paad], ignore_index=True)

X_geo = pd.read_pickle(os.path.join(OUT_DIR, "geo_expr_log2.pkl"))
final_genes = sorted(set(X_geo.columns).intersection(set(X_tcga.columns)))
print(f"\n[OK] Final intersected genes across GEO Microarrays + TCGA RNA-Seq: {len(final_genes)}")

X_tcga[final_genes].to_pickle(os.path.join(OUT_DIR, "tcga_expr_log2tpm.pkl"))
m_tcga.to_csv(os.path.join(OUT_DIR, "tcga_metadata.csv"), index=False)
print(f"Saved TCGA matrix ({X_tcga.shape[0]} samples x {len(final_genes)} genes) -> {OUT_DIR}")