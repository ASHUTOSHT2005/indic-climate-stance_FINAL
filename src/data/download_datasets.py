"""Reproducible download script for Indic Climate Stance and GWStance datasets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("download_datasets", "data/manifests/download_datasets.log")


def clone_if_missing(repo_url: str, dest_dir: Path, force: bool = False) -> Path:
    """Clone a git repository if destination directory does not already exist."""
    if dest_dir.exists() and any(dest_dir.iterdir()) and not force:
        logger.info("Dataset directory already present: %s", dest_dir)
        return dest_dir

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", repo_url, str(dest_dir)]
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logger.info("Cloned %s -> %s", repo_url, dest_dir)
    return dest_dir


def download_all(config_path: str | None = None, force: bool = False) -> None:
    """Download/verify both Indic Climate Stance and GWStance repositories."""
    cfg = load_config(config_path)
    indic_url = cfg["datasets"]["indic_climate_stance"]["repo_url"]
    indic_dir = resolve_path(cfg["paths"]["indic_raw_dir"])
    gw_url = cfg["datasets"]["gwstance"]["repo_url"]
    gw_dir = resolve_path(cfg["paths"]["gwstance_raw_dir"])

    clone_if_missing(indic_url, indic_dir, force=force)
    clone_if_missing(gw_url, gw_dir, force=force)
    logger.info("All external dataset repositories verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Indic Climate Stance and GWStance datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-clone even if directory exists")
    args = parser.parse_args()
    download_all(args.config, force=args.force)


if __name__ == "__main__":
    main()
