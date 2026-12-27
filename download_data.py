import os
import ssl
import time
import urllib.request

SAVE_DIR = r"D:\data\raw"
os.makedirs(SAVE_DIR, exist_ok=True)

# Bypass local proxy/antivirus self-signed SSL certificate errors
SSL_CTX = ssl._create_unverified_context()

def download_with_retry(url, dest_path, retries=3):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024:
        print(f"  [Skip] Already downloaded: {os.path.basename(dest_path)}")
        return True

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as resp:
                expected_size = resp.headers.get("Content-Length")
                expected_size = int(expected_size) if expected_size else None

                tmp_path = dest_path + ".part"
                downloaded = 0
                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                if expected_size and downloaded != expected_size:
                    raise IOError(f"Incomplete download ({downloaded}/{expected_size} bytes)")

                os.replace(tmp_path, dest_path)
                print(f"  [OK] {os.path.basename(dest_path)} ({downloaded / (1024*1024):.1f} MB)")
                return True
        except Exception as e:
            print(f"  [Retry {attempt}/{retries}] {os.path.basename(dest_path)} failed: {e}")
            time.sleep(3)
    return False

gse_ids = ["GSE26566", "GSE76297", "GSE89749", "GSE62452", "GSE71729", "GSE32225"]
print("=== Downloading Series Matrices ===")
for gse in gse_ids:
    prefix = gse[:-3] + "nnn"
    filename = f"{gse}_series_matrix.txt.gz"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{filename}"
    download_with_retry(url, os.path.join(SAVE_DIR, filename))

gpl_ids = ["GPL6104", "GPL17586", "GPL10558", "GPL6244", "GPL8432"]
print("\n=== Downloading Platform Probe Annotations ===")
for gpl in gpl_ids:
    prefix = gpl[:-3] + "nnn"
    filename = f"{gpl}_family.soft.gz"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/soft/{filename}"
    download_with_retry(url, os.path.join(SAVE_DIR, filename))

print(f"\nDone! Check {SAVE_DIR} for your 6 series matrices and 5 GPL tables.")