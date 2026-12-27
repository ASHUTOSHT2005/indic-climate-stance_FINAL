"""Compatibility entry point for the shared weighted training pipeline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train_stance_model import main

if __name__ == "__main__":
    main()
