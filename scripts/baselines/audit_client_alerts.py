"""Measure held-out FLTrust client alerts from recorded research runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from flids.eval.metrics import detection_auc
from scripts.baselines.audit_clean_probe import DEVELOPMENT, HELD_OUT


TARGET_CLEAN_ALERT_RATE = 0.10


def read_csv(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def archived_runs(results):
    evidence = read_csv(results / "phase3-fltrust-evidence.csv")
    detection = read_csv(results / "baselines/detection_report.csv")
    cohorts = {
        "clean": [row for row in evidence if row["condition"] == "clean_fltrust"],
        "inbounds_free": [row for row in evidence if row["condition"] == "archived_fltrust_inbounds_free"],
        "oob_999": [row for row in detection
                    if row["aggregator"] == "fltrust" and row["trigger"] == "oob_999"],
    }
    expected = set(DEVELOPMENT + HELD_OUT)
    runs = {}
    for condition, rows in cohorts.items():
        if len(rows) != len(expected) or {int(row["seed"]) for row in rows} != expected:
            raise ValueError(f"Expected one archived {condition} run per audit seed")
        runs[condition] = {int(row["seed"]): results / row["run_id"] for row in rows}
    return runs


def read_run(run, condition, seed):
    with (run / "config.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    with (run / "summary.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        rounds = [json.loads(line) for line in stream if line.strip()]

    attack = cfg["attack"]
    malicious = attack["malicious_clients"]
    n_clients = cfg["data"]["n_clients"]
    round_count = cfg["federated"]["rounds"]
    if cfg["seed"] != seed or cfg["federated"]["aggregator"] != "fltrust":
        raise ValueError(f"Unexpected seed or aggregator in {run.name}")
    trigger = (attack.get("trigger") or {}).get("name")
    if condition == "clean":
        if attack["enabled"] or malicious:
            raise ValueError(f"Calibration/control run {run.name} must be attack-free")
    elif (not attack["enabled"] or not malicious or trigger != condition
          or attack["attack_window"] != [1, round_count]):
        raise ValueError(f"Unexpected trigger or client labels in {run.name}")
    if not rounds or [row["round"] for row in rounds] != list(range(round_count)):
        raise ValueError(f"Missing rounds in {run.name}")

    scores = 1.0 - np.asarray([row["trust_scores"] for row in rounds], dtype=float)
    if scores.shape != (len(rounds), n_clients) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid trust scores in {run.name}")
    labels = np.isin(np.arange(n_clients), malicious)
    removed = np.array([np.isin(np.arange(n_clients), row["removed_clients"]) for row in rounds])
    return scores, labels, removed, summary


def count_flags(choices, labels):
    return {"malicious": int(choices[:, labels].sum()),
            "honest": int(choices[:, ~labels].sum())}


def summarize_held_out(run, threshold):
    scores, labels, removed, summary = run
    return {
        "run_id": summary["run_id"],
        "honest_client_rounds": len(scores) * int((~labels).sum()),
        "malicious_client_rounds": len(scores) * int(labels.sum()),
        "recorded_exclusions": count_flags(removed, labels),
        "shadow_alerts": count_flags(scores > threshold, labels),
        "mean_round_auc": float(np.mean([detection_auc(row, labels) for row in scores])) if labels.any() else None,
        "final_raw_asr": summary.get("asr_final"),
        "final_macro_f1": summary["final"]["macro_f1"],
    }


def audit(results):
    paths = archived_runs(results)
    calibration = [read_run(paths["clean"][seed], "clean", seed)[0].ravel() for seed in DEVELOPMENT]
    scores = np.concatenate(calibration)
    threshold = float(np.quantile(scores, 1 - TARGET_CLEAN_ALERT_RATE, method="higher"))
    return {
        "calibration_seeds": list(DEVELOPMENT),
        "evaluation_seeds": list(HELD_OUT),
        "calibration_client_rounds": len(scores),
        "target_clean_alert_rate": TARGET_CLEAN_ALERT_RATE,
        "score_cutoff": threshold,
        "cohorts": {condition: [dict(seed=seed, **summarize_held_out(
            read_run(runs[seed], condition, seed), threshold)) for seed in HELD_OUT]
            for condition, runs in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(audit(args.results), indent=2))


if __name__ == "__main__":
    main()
