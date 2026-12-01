# download_big.py - Download the large datasets that are not stored in the repository.
#
# datasets/big/diabetic_data.csv ("Diabetes 130-US hospitals", 19 MB) is too big to keep
# in git, so it is downloaded from the UCI Machine Learning Repository instead.
#
# Usage:  python datasets/download_big.py

import io
import os
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
URL = ("https://archive.ics.uci.edu/static/public/296/"
       "diabetes+130-us+hospitals+for+years+1999-2008.zip")
TARGET = os.path.join(HERE, "big", "diabetic_data.csv")

if os.path.exists(TARGET):
    print(f"{os.path.relpath(TARGET, HERE)} already exists, nothing to do.")
else:
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    with open(TARGET, "wb") as f:
        f.write(archive.read("diabetic_data.csv").replace(b"\r\n", b"\n"))
    print(f"Saved {os.path.relpath(TARGET, HERE)} ({os.path.getsize(TARGET) / 1e6:.1f} MB)")
