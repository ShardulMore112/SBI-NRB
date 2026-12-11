from __future__ import annotations
import argparse
from pathlib import Path
import yaml
from .runner import run

def main():
    parser = argparse.ArgumentParser(description="Fast CIFAR-10 SBI/NRB paper workflow")
    parser.add_argument("--config", default="configs/cifar10_quick.yaml")
    parser.add_argument("--analyze-only", action="store_true", help="Reuse saved CNN/TinyViT checkpoints; do not retrain")
    args = parser.parse_args()
    with open(Path(args.config), encoding="utf-8") as handle: cfg = yaml.safe_load(handle)
    out = run(cfg, analyze_only=args.analyze_only)
    print(f"Done. Results: {out}")
