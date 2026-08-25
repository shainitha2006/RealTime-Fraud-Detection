from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "creditcard.csv"
URL = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"

OUT.parent.mkdir(exist_ok=True)
if OUT.exists() and OUT.stat().st_size > 1000:
    print(f"Dataset already exists: {OUT}")
else:
    print("Downloading creditcard.csv ...")
    req = Request(URL, headers={"User-Agent": "SentinelPay/1.0"})
    tmp = OUT.with_suffix(".download")
    with urlopen(req, timeout=120) as response, open(tmp, "wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(OUT)
    print(f"Saved: {OUT}")
