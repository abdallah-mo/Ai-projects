import urllib.request
import zipfile
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML_1M_DIR = os.path.join(DATA_DIR, "ml-1m")


def download_movielens_1m(force=False):
    if os.path.exists(ML_1M_DIR) and not force:
        required = ["ratings.dat", "movies.dat", "users.dat"]
        if all(os.path.exists(os.path.join(ML_1M_DIR, f)) for f in required):
            print(f"MovieLens 1M already exists at {ML_1M_DIR}")
            return ML_1M_DIR
        else:
            print("Data directory exists but files are missing, re-creating...")

    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "ml-1m.zip")

    if not os.path.exists(zip_path):
        print(f"Trying to download from {ML_1M_URL}...")
        try:
            req = urllib.request.Request(ML_1M_URL, headers={"User-Agent": "Mozilla/5.0"})
            resp = urllib.request.urlopen(req, timeout=30)
            with open(zip_path, "wb") as f:
                f.write(resp.read())
            print("Download complete.")
        except Exception as e:
            print(f"Download failed: {e}")
            print("Creating embedded real movie dataset instead...")
            return _use_real_movies()

    print("Extracting...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        print(f"Extracted to {ML_1M_DIR}")
        return ML_1M_DIR
    except Exception as e:
        print(f"Extraction failed: {e}")
        print("Creating embedded real movie dataset instead...")
        return _use_real_movies()


def _use_real_movies():
    from data.real_movies import create_real_dataset
    return create_real_dataset()


def get_file_paths(data_dir=None):
    if data_dir is None:
        data_dir = ML_1M_DIR
    return {
        "ratings": os.path.join(data_dir, "ratings.dat"),
        "movies": os.path.join(data_dir, "movies.dat"),
        "users": os.path.join(data_dir, "users.dat"),
    }


if __name__ == "__main__":
    download_movielens_1m()
