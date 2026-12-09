"""Re-evaluate archived Neural Cleanse scores at the original clean threshold."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from flids.eval.metrics import detection_auc


def read_archive(path):
    with path.open(encoding="utf-8", newline="") as stream:
        lines = stream.readlines()
    metadata = dict(line[2:].strip().split(",", 1) for line in lines if line.startswith("# "))
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    return rows, metadata


def audit(calibration_path, evaluation_path):
    calibration, calibration_meta = read_archive(calibration_path)
    evaluation, evaluation_meta = read_archive(evaluation_path)
    calibration_seeds = {int(row["clean_model_seed"]) for row in calibration}
    threshold = float(calibration_meta["threshold_p95"])
    if not calibration_seeds or not np.isfinite(threshold):
        raise ValueError("The archive must have clean calibration seeds and a finite threshold")

    scores = {"clean": {}, "backdoor": {}}
    for row in evaluation:
        seed = int(row["seed"])
        if seed in calibration_seeds:
            raise ValueError(f"Evaluation seed {seed} was also used for calibration")
        model = scores[row["model"]]
        if seed in model:
            raise ValueError(f"Duplicate evaluation row for seed {seed} and model {row['model']}")
        model[seed] = float(row["max_anomaly_index"])

    seeds = sorted(scores["clean"])
    if not seeds or scores["clean"].keys() != scores["backdoor"].keys():
        raise ValueError("Evaluation requires one clean and one backdoored model per seed")
    clean = np.array([scores["clean"][seed] for seed in seeds])
    backdoor = np.array([scores["backdoor"][seed] for seed in seeds])
    labels = np.repeat([0, 1], len(seeds))
    all_scores = np.concatenate((clean, backdoor))
    if not np.isfinite(all_scores).all():
        raise ValueError("Evaluation scores must be finite")
    return {
        "trigger": evaluation_meta["trigger"],
        "calibration_seeds": sorted(calibration_seeds),
        "evaluation_seeds": seeds,
        "threshold": threshold,
        "auc": detection_auc(all_scores, labels),
        "correctly_ranked_pairs": int((backdoor > clean).sum()),
        "true_positives": int((backdoor > threshold).sum()),
        "false_positives": int((clean > threshold).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path("results/calibration/nc_null.csv"))
    parser.add_argument("--evaluation", type=Path,
                        default=Path("results/baselines/nc_roc_inbounds_free.csv"))
    args = parser.parse_args()
    print(json.dumps(audit(args.calibration, args.evaluation), indent=2))


if __name__ == "__main__":
    main()
