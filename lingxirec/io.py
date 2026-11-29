"""Fingerprint experiment files and write audit records atomically."""

import hashlib
import json
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf8", newline="\n", delete=False
    ) as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)
