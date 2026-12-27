import gzip
import os
import pandas as pd

RAW_DIR = r"D:\ML_PROJECT\data\raw"

for gse in ["GSE71729", "GSE89749"]:
    path = os.path.join(RAW_DIR, f"{gse}_series_matrix.txt.gz")
    print(f"\n==================== {gse} ALL SAMPLE HEADERS ====================")
    headers = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_"):
                key = line.split("\t")[0]
                vals = [x.strip('"') for x in line.strip().split("\t")[1:]]
                headers.setdefault(key, []).append(vals)
            elif line.startswith("!series_matrix_table_begin"):
                break

    for key, lists in headers.items():
        if any(k in key for k in ["title", "source", "characteristics", "description"]):
            for idx, vals in enumerate(lists):
                s = pd.Series(vals)
                print(f"  {key}[{idx}] (unique={s.nunique()}): {s.value_counts().head(8).to_dict()}")

# Also check how GPL17586 formats gene_assignment
gpl_path = os.path.join(RAW_DIR, "GPL17586_annot.tsv.gz")
skip_rows = 0
with gzip.open(gpl_path, "rt", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if line.startswith(("ID\t", '"ID"\t')):
            skip_rows = i
            break
df_gpl = pd.read_csv(gpl_path, sep="\t", skiprows=skip_rows, nrows=10, low_memory=False)
print("\n==================== GPL17586 gene_assignment EXAMPLES ====================")
print(df_gpl[["ID", "gene_assignment"]].dropna().head(5).to_string(index=False))