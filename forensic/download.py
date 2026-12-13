"""Fetch public assets only when missing and check each file before use."""
import hashlib
from pathlib import Path
import shutil
import urllib.request

REV = "509a1a6a33f9ee7b0c48f9d27334086d3d8905c4"
SOURCES = {
    "data": f"datasets/d0rj/SemEval2024-task8/resolve/{REV}/subtaskB",
    "assets/bert": "google-bert/bert-base-cased/resolve/main",
    "assets/gpt2": "openai-community/gpt2/resolve/main",
}


def digest(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch():
    for line in Path("checksums.txt").read_text().splitlines():
        expected, name = line.split()
        path = Path(name)
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch. Inspect {path} before replacing it.")
            print("Verified", path)
            continue
        directory = path.parent.as_posix()
        filename = path.name.replace(".parquet", "-00000-of-00001.parquet")
        url = f"https://huggingface.co/{SOURCES[directory]}/{filename}"
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=180) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(temp) != expected:
            raise ValueError(f"Unexpected content from {url}")
        temp.replace(path)
        print("Downloaded", path)


if __name__ == "__main__":
    fetch()
