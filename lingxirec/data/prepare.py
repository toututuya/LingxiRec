"""Restore the pinned Amazon Industrial release used by LingxiRec."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from lingxirec.paths import DATA

REVISION = "0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1"
BASE_URL = f"https://raw.githubusercontent.com/AkaliKong/MiniOneRec/{REVISION}/data/Amazon"
DEFAULT_DEST = DATA
NAME = "Industrial_and_Scientific"
SPLIT = f"{NAME}_5_2016-10-2018-11"
FILES = {
    f"train/{SPLIT}.csv": "da5f2af4f5047e18023dd4792f65a48bd7c8eab90447dd682fb48ca255d25f8c",
    f"valid/{SPLIT}.csv": "12bbb02bced0bd754a8b4e0f9ca4086416e30d12b0b73a2c95e7b195dd67385a",
    f"test/{SPLIT}.csv": "973dd1db4fd549f3f2b40a0f039dbae157ebb92c716197cc246401e4e82c3a46",
    f"info/{SPLIT}.txt": "bdc51fd9636e361db095c84de4e2650b3dd9606812c92e7a01f3b77c5c1a84f7",
    f"index/{NAME}.index.json": "53f1aefbe8b8aa774326c122606c6525300c5a325e7b78817739d465aeb335f8",
    f"index/{NAME}.item.json": "937600c7a03652f55864a1d12d6e9fe8ca3e24ecc4e255a88216b25c5f949496",
    f"index/{NAME}.emb-qwen-td.npy": "91a1c875e4b009f3a07b5febf00c2ef62a3813a55cfe873b825e18e32df1dd0b",
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore(relative, expected, dest, source=None):
    target = dest / relative
    if target.is_file() and sha256(target) == expected:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        incoming = (source / relative).open("rb") if source else urlopen(f"{BASE_URL}/{relative}", timeout=90)
        with incoming, staged.open("wb") as output:
            shutil.copyfileobj(incoming, output)
        if sha256(staged) != expected:
            raise ValueError(f"SHA-256 mismatch for {relative} at upstream revision {REVISION}")
        staged.replace(target)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Reuse files from an existing data/Amazon directory")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args(argv)
    for name, expected in FILES.items():
        restored = restore(name, expected, args.dest, args.source)
        print("Restored" if restored else "Verified", name)


if __name__ == "__main__":
    main()
