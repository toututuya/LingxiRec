"""Resolve shared repository resources independently of the caller's working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Amazon"
VENDOR = ROOT / "vendor" / "minionerec"
