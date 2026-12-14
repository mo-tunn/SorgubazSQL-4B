"""Fetch the pinned TURSpider source and validate its databases."""

import os
from pathlib import Path
import subprocess

from src.turspider import REVISION, validate


ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / "data/upstream/TURSpider"
DATABASES = ROOT / "data/turspider_databases"


def main():
    if not CHECKOUT.exists():
        CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/alibugra/TURSpider.git", str(CHECKOUT)], check=True)
        subprocess.run(["git", "-C", str(CHECKOUT), "checkout", "--detach", REVISION], check=True)
    os.environ["TURSPIDER_CHECKOUT"] = str(CHECKOUT)
    os.environ["TURSPIDER_DATABASES"] = str(DATABASES)
    os.environ["TURSPIDER_FINAL_DATASET"] = str(ROOT / "data/turspider_strict_final")
    print(validate(ROOT / "configs/turspider-manifest.json", extract=not DATABASES.exists()))


if __name__ == "__main__":
    main()
