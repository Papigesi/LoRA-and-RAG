import zipfile
import urllib.request
from pathlib import Path
import shutil

URL = "https://object.pouta.csc.fi/OPUS-SETIMES/v2/moses/en-tr.txt.zip"

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
WMT16_DIR= RAW_DIR / "wmt16_en_tr"

ZIP_PATH = RAW_DIR / "wmt16_en_tr_train.zip"
EXTRACT_DIR = RAW_DIR / "wmt16_en_tr_train_extracted"

WMT16_DIR.mkdir(parents=True, exist_ok=True)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Downloading SETIMES v2 English-Turkish corpus...")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"Downloaded to: {ZIP_PATH}")

    print("Extracting zip file...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)

    en_files = list(EXTRACT_DIR.rglob("*.en"))
    tr_files = list(EXTRACT_DIR.rglob("*.tr"))

    if not en_files or not tr_files:
        raise FileNotFoundError(
            "Could not find .en and .tr files after extraction. "
            "Please check the extracted folder manually."
        )

    en_file = en_files[0]
    tr_file = tr_files[0]

    print(f"Found English file: {en_file}")
    print(f"Found Turkish file: {tr_file}")

    shutil.copy(en_file, WMT16_DIR / "train.eng")
    shutil.copy(tr_file, WMT16_DIR / "train.tur")

    print("Successfully Completed.")
    print(f"Saved: {WMT16_DIR / 'train.eng'}")
    print(f"Saved: {WMT16_DIR / 'train.tur'}")


if __name__ == "__main__":
    main()