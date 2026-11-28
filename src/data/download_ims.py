import argparse
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URLS = ["https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip",
        "https://data.nasa.gov/docs/legacy/IMS.zip"]
RAR_NAMES = {1: "1st_test.rar", 2: "2nd_test.rar", 3: "3rd_test.rar"}
DIR_KEYS = {1: ("1st_test",), 2: ("2nd_test",), 3: ("3rd_test", "4th_test")}
README = "Readme Document for IMS Bearing Data.pdf"
WIN_7Z = os.path.join(os.environ.get("ProgramFiles", "C:/Program Files"), "7-Zip", "7z.exe")
TS = re.compile(r"\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}")

def read_file(path):
    return pd.read_csv(path, sep=r"\s+", header=None).to_numpy(np.float32)

def find_test_dir(root, test):
    best, best_n = None, 0
    for d, _, files in os.walk(root):
        n = sum(1 for f in files if TS.fullmatch(f))
        if any(k in d.replace("\\", "/") for k in DIR_KEYS[test]) and n > best_n:
            best, best_n = d, n
    return best

def list_files(test_dir):
    files = sorted(f for f in os.listdir(test_dir) if TS.fullmatch(f))
    t = pd.to_datetime(files, format="%Y.%m.%d.%H.%M.%S")
    return pd.DataFrame({"file": files, "time": t, "hours": (t - t[0]).total_seconds() / 3600})

def download(path):
    if os.path.exists(path) and zipfile.is_zipfile(path):
        print(f"using existing {path}")
        return
    for url in URLS:
        try:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
            if zipfile.is_zipfile(path):
                return
            print("  not a zip file, trying the next source")
        except Exception as e:
            print(f"  failed: {e}")
    raise SystemExit("download failed from all sources")

def unpack(archive, out, members=()):
    seven = shutil.which("7z") or shutil.which("7za") or (WIN_7Z if os.path.exists(WIN_7Z) else None)
    if archive.lower().endswith(".rar") and shutil.which("unrar"):
        cmd = ["unrar", "x", "-o+", "-inul", archive, out + os.sep]
    elif seven:
        cmd = [seven, "x", "-y", f"-o{out}", archive, *members]
    elif os.name == "nt" and shutil.which("tar"):
        cmd = ["tar", "-xf", archive, "-C", out, *members]
    else:
        raise SystemExit("no extractor found: install p7zip-full and unrar (Linux) or 7-Zip (Windows)")
    print("  extracting", os.path.basename(archive))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

def extract(zip_path, out, test):
    with zipfile.ZipFile(zip_path) as z:
        inner = next((n for n in z.namelist() if n.lower().endswith(".7z")), None)
        if inner is None:
            raise SystemExit("unexpected archive layout: no .7z file inside the zip")
        seven_path = z.extract(inner, out)
    unpack(seven_path, out, [RAR_NAMES[test], README])
    rar = os.path.join(out, RAR_NAMES[test])
    unpack(rar, out)
    os.remove(seven_path)
    os.remove(rar)
    if not os.listdir(os.path.dirname(seven_path)):
        os.rmdir(os.path.dirname(seven_path))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join("data", "raw", "ims"))
    p.add_argument("--test", type=int, choices=[1, 2, 3], default=2)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test_dir = find_test_dir(args.out, args.test)
    if test_dir is None: 
        zip_path = os.path.join(args.out, "ims_download.zip")
        download(zip_path)
        extract(zip_path, args.out, args.test)
        test_dir = find_test_dir(args.out, args.test)
    if test_dir is None:
        raise SystemExit(f"no data files for test {args.test} under {args.out}")

    df = list_files(test_dir)
    shapes = {read_file(os.path.join(test_dir, df.file.iloc[i])).shape for i in (0, len(df) // 2, -1)}
    gaps = np.diff(df.hours) * 60
    df.to_csv(os.path.join(test_dir, "files.csv"), index=False)
    pdfs = [os.path.join(d, f) for d, _, fs in os.walk(args.out) for f in fs if f.lower().endswith(".pdf")]

    print(f"\ntest {args.test}: {test_dir}")
    print(f"files: {len(df)} | {df.time.iloc[0]} -> {df.time.iloc[-1]} | {df.hours.iloc[-1]:.1f} h")
    print(f"interval: median {np.median(gaps):.1f} min, max {gaps.max():.1f} min, "
          f"gaps > 15 min: {(gaps > 15).sum()}")
    print(f"file shape (first, middle, last): {sorted(shapes)}")
    print(f"readme: {pdfs if pdfs else 'not found'}")
    if len(shapes) != 1:
        raise SystemExit("files have different shapes - check the data")

if __name__ == "__main__":
    main()