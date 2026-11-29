"""Downloads SMS Spam Collection (automatic) and the phishing URL dataset (needs Kaggle)."""
import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def get_sms():
    if (RAW / "SMSSpamCollection").exists():
        print("SMS dataset already present")
        return
    print("Downloading SMS Spam Collection ...")
    data = urllib.request.urlopen(SMS_URL, timeout=60).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(RAW)
    print("OK ->", RAW / "SMSSpamCollection")


def get_urls():
    if (RAW / "phishing_site_urls.csv").exists():
        print("URL dataset already present")
        return
    if shutil.which("kaggle"):
        print("Downloading from Kaggle ...")
        subprocess.run(["kaggle", "datasets", "download", "-d", "taruntiwarihp/phishing-site-urls",
                        "-p", str(RAW), "--unzip"], check=True)
    else:
        print("\n[MANUAL STEP] Kaggle CLI not found. Download this file in your browser:\n"
              "  https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls\n"
              f"and put phishing_site_urls.csv in {RAW}\n")


if __name__ == "__main__":
    get_sms()
    get_urls()
