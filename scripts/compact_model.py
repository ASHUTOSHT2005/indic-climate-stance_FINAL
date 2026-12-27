"""Export an FP16 copy and compare on provided unlabelled regression examples."""

import argparse
import csv
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import FILES, Classifier, model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--examples", default="data/evaluation/input.csv")
    args = parser.parse_args()
    source = model_path()
    with open(args.examples, encoding="utf-8-sig") as f:
        examples = list(dict.fromkeys(row["text"] for row in csv.DictReader(f)))
    if not examples:
        raise ValueError("No regression examples")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        if name != "model.safetensors" and (source / name).is_file():
            shutil.copyfile(source / name, args.output / name)
    weights = load_file(source / "model.safetensors")
    half = {
        name: t.half() if t.is_floating_point() else t for name, t in weights.items()
    }
    save_file(half, args.output / "model.safetensors", metadata={"format": "pt"})
    del half, weights
    config = args.output / "config.json"
    cfg = json.loads(config.read_text())
    cfg["dtype"] = "float16"
    config.write_text(json.dumps(cfg, indent=2))
    os.environ["MODEL_DIR"] = str(source)
    reference = Classifier()(examples)
    gc.collect()
    os.environ["MODEL_DIR"] = str(args.output)
    compact = Classifier()(examples)
    changed = sum(
        a["label"] != b["label"] for a, b in zip(reference, compact, strict=True)
    )
    diff = max(
        abs(a["probabilities"][k] - b["probabilities"][k])
        for a, b in zip(reference, compact, strict=True)
        for k in a["probabilities"]
    )
    print(
        json.dumps(
            {
                "examples": len(examples),
                "changed_labels": changed,
                "max_score_delta": diff,
                "bytes": (args.output / "model.safetensors").stat().st_size,
            },
            indent=2,
        )
    )
    if changed or not np.isfinite(diff) or diff > 0.01:
        raise SystemExit("Regression threshold exceeded. Keep original checkpoint.")


if __name__ == "__main__":
    main()
