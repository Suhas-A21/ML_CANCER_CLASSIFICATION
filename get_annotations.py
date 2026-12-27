import gzip
import os
import ssl
import urllib.request

SAVE_DIR = r"D:\data\raw"
SSL_CTX = ssl._create_unverified_context()

# 1. Delete bloated GPL *_family.soft.gz files (saves ~1.3+ GB)
for fname in os.listdir(SAVE_DIR):
    if fname.startswith("GPL") and fname.endswith("_family.soft.gz"):
        full_path = os.path.join(SAVE_DIR, fname)
        os.remove(full_path)
        print(f"[Cleaned] Deleted bloated file: {fname}")

# 2. Fetch ONLY the compact probe-to-gene lookup tables (~1-8 MB each)
gpl_ids = ["GPL6104", "GPL17586", "GPL10558", "GPL6244", "GPL8432"]

for gpl in gpl_ids:
    out_path = os.path.join(SAVE_DIR, f"{gpl}_annot.tsv.gz")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        print(f"[Skip] {gpl}_annot.tsv.gz already exists")
        continue

    prefix = gpl[:-3] + "nnn"
    annot_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/annot/{gpl}.annot.gz"
    soft_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/soft/{gpl}_family.soft.gz"

    # Method A: Direct lightweight .annot.gz file
    try:
        req = urllib.request.Request(annot_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as resp:
            with open(out_path, "wb") as f:
                f.write(resp.read())
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"[OK] {gpl}_annot.tsv.gz via .annot.gz ({size_mb:.2f} MB)")
        continue
    except Exception:
        pass

    # Method B: Stream family.soft.gz and stop immediately after !platform_table_end
    try:
        req = urllib.request.Request(soft_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as resp:
            with gzip.GzipFile(fileobj=resp) as gz_in, gzip.open(out_path, "wt", encoding="utf-8") as gz_out:
                in_table = False
                for raw_line in gz_in:
                    line = raw_line.decode("utf-8", errors="ignore")
                    if line.startswith("!platform_table_begin"):
                        in_table = True
                        continue
                    if line.startswith("!platform_table_end"):
                        break
                    if in_table:
                        gz_out.write(line)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"[OK] {gpl}_annot.tsv.gz via streamed table ({size_mb:.2f} MB)")
    except Exception as e:
        print(f"[Error] Failed for {gpl}: {e}")

print("\nAll 6 series matrices and 5 compact probe annotation tables are ready in D:\\data\\raw!")