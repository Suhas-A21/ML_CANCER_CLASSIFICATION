import gzip
import os
import pandas as pd

TARGET_FILE = "GSE26566_series_matrix.txt.gz"

def find_raw_dir():
    # Check common locations first
    candidates = [
        r"D:\ML_PROJECT\data\raw",
        r"D:\ML_PROJECT\raw",
        r"D:\ML_PROJECT",
        r"D:\data\raw",
        r"D:\raw",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw"),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, TARGET_FILE)):
            return path

    # Fallback: shallow search on D:\ (up to 3 levels deep)
    for root, dirs, files in os.walk("D:\\"):
        depth = root[3:].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        if TARGET_FILE in files:
            return root

    raise FileNotFoundError(
        f"Could not find {TARGET_FILE} anywhere on D:\\. "
        "Check where your downloaded .gz files are stored or re-run download_data.py."
    )

RAW_DIR = find_raw_dir()
BASE_DIR = os.path.dirname(RAW_DIR) if os.path.basename(RAW_DIR).lower() == "raw" else RAW_DIR
OUT_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

print(f"[OK] Found raw data in: {RAW_DIR}")
print(f"[OK] Processed outputs will save to: {OUT_DIR}\n")

gse_ids = ["GSE26566", "GSE76297", "GSE89749", "GSE62452", "GSE71729", "GSE32225"]
all_meta = []

print("=== 1. VERIFYING SAMPLE LABELS & INTENSITY SCALES ===")
for gse in gse_ids:
    path = os.path.join(RAW_DIR, f"{gse}_series_matrix.txt.gz")
    meta = {}
    char_idx = 0

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["sample_id"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta["title"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                meta["source"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                meta[f"char_{char_idx}"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
                char_idx += 1
            elif line.startswith("!series_matrix_table_begin"):
                break

    df_meta = pd.DataFrame(meta)
    df_meta.insert(0, "cohort", gse)
    all_meta.append(df_meta)

    df_expr = pd.read_csv(path, sep="\t", comment="!", index_col=0, low_memory=False)
    val_min, val_max = df_expr.min().min(), df_expr.max().max()
    needs_log2 = "YES (max > 50)" if val_max > 50 else "No (already log2)"

    print(f"\n[{gse}] Samples: {df_expr.shape[1]} | Rows: {df_expr.shape[0]} | Range: [{val_min:.2f}, {val_max:.2f}] -> log2? {needs_log2}")
    print(f"  source: {df_meta['source'].value_counts().head(6).to_dict()}")
    for c in [col for col in df_meta.columns if col.startswith("char_")]:
        print(f"  {c}: {df_meta[c].value_counts().head(6).to_dict()}")

pd.concat(all_meta, ignore_index=True).to_csv(os.path.join(OUT_DIR, "raw_sample_metadata.csv"), index=False)

print("\n=== 2. VERIFYING PLATFORM (GPL) GENE SYMBOL COLUMNS ===")
for gpl in ["GPL6104", "GPL17586", "GPL10558", "GPL6244", "GPL8432"]:
    path = os.path.join(RAW_DIR, f"{gpl}_annot.tsv.gz")
    if not os.path.exists(path):
        print(f"\n[{gpl}] Missing {path}")
        continue
    skip_rows = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.startswith(("ID\t", '"ID"\t')):
                skip_rows = i
                break
    df_gpl = pd.read_csv(path, sep="\t", skiprows=skip_rows, nrows=2, low_memory=False)
    print(f"\n[{gpl}] Columns: {list(df_gpl.columns)}")
    print(df_gpl.iloc[:, :min(6, df_gpl.shape[1])].to_string(index=False))