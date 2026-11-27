"""Download Unihan (Unicode) into work/dict/unihan_dl/ - needed by utils/trad.py
(simplified → traditional repair of OCR output).

    python -m utils.get_unihan
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip"
OUT = Path(__file__).resolve().parent.parent / "work/dict/unihan_dl"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(URL, timeout=120).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(OUT)
    print("→", OUT / "Unihan_Variants.txt")
