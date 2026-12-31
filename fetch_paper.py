"""Fetch and integrity-check frozen paper artifacts. Python 3.11+, standard library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/Lauyang112358/HSI-Abundance-Residual/releases/download/paper-v1/"
CACHE = ROOT / "assets" / "downloads"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name, expected):
    path = CACHE / name
    if path.is_file() and digest(path) == expected:
        return path
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL + name, timeout=180) as response, tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                try:
                    shutil.copyfileobj(response, tmp)
                finally:
                    tmp.close()
                    if digest(Path(tmp.name)) != expected:
                        Path(tmp.name).unlink()
                        raise ValueError("Checksum mismatch: " + name)
            os.replace(tmp.name, path)
            return path
        except (OSError, ValueError) as error:
            print(name, error, flush=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def install(name, verify):
    metadata = json.loads((ROOT / "paper_assets" / (name + ".json")).read_text("utf8"))
    missing = {}
    for key, (size, expected) in metadata["files"].items():
        path = (ROOT / key).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(key)
        if path.exists():
            if path.stat().st_size != size or digest(path) != expected:
                raise ValueError(f"Different existing file, refusing to overwrite {path}")
        else:
            missing[key] = path
    if verify and missing:
        raise FileNotFoundError(next(iter(missing.values())))
    if missing:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=CACHE) as buffer:
            for part, expected in metadata["parts"].items():
                print("Checking", part, flush=True)
                with fetch(part, expected).open("rb") as source:
                    shutil.copyfileobj(source, buffer)
            with zipfile.ZipFile(buffer) as archive:
                for key, path in missing.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(key) as source, tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                        shutil.copyfileobj(source, tmp)
                    temp = Path(tmp.name)
                    if digest(temp) != metadata["files"][key][1]:
                        temp.unlink()
                        raise ValueError(key)
                    os.replace(temp, path)
    print(name, len(metadata["files"]), "files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="*", default=['abundance', 'paired64'])
    parser.add_argument("--verify", action="store_true", help="Offline verification only")
    args = parser.parse_args()
    for bundle in args.bundles:
        if Path(bundle).name != bundle:
            parser.error("Invalid bundle name")
        install(bundle, args.verify)
