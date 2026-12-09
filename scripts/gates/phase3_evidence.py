"""Summarize Phase 3 evidence from archived and independently supplied aggregate scores."""

import argparse
import csv
import json
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from scripts.baselines.audit_clean_probe import DEVELOPMENT, HELD_OUT
from scripts.baselines.audit_client_alerts import read_csv


ROBUSTNESS_COLUMNS = {
    "seed", "baseline_run_id", "artifact_id", "raw_asr", "delta_asr",
    "detection_auc", "macro_f1", "honest_exclusions", "honest_client_rounds",
}
DETECTOR_COLUMNS = {
    "seed", "artifact_id", "attack_auc", "control_auc", "poisoned_alerts",
    "poisoned_client_rounds", "honest_alerts", "honest_client_rounds",
    "clean_alerts", "clean_client_rounds",
}


def rate(row, column, lower=0.0):
    value = float(row[column])
    if not lower <= value <= 1.0:
        raise ValueError(f"{column} for seed {row['seed']} is outside [{lower}, 1]")
    return value


def count(row, numerator, denominator):
    flagged, total = int(row[numerator]), int(row[denominator])
    if not 0 <= flagged <= total or total == 0:
        raise ValueError(f"Invalid {numerator}/{denominator} for seed {row['seed']}")
    return flagged, total


def indexed(rows, seeds, label):
    by_seed = {int(row["seed"]): row for row in rows}
    if len(rows) != len(seeds) or by_seed.keys() != set(seeds):
        raise ValueError(f"Expected exactly one {label} row for each seed in {list(seeds)}")
    return by_seed


def supplied(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headings = reader.fieldnames or []
        if len(headings) != len(columns) or set(headings) != columns:
            raise ValueError(f"Expected each evidence column exactly once in {path.name}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Evidence row does not match the header in {path.name}")
    by_seed = indexed(rows, HELD_OUT, "held-out evidence")
    for row in by_seed.values():
        artifact_id = row["artifact_id"].strip()
        if not artifact_id or len(artifact_id) > 120 or not artifact_id.isprintable():
            raise ValueError("Each evidence row needs a short, printable provenance identifier")
    return by_seed


def archived_comparison(rows):
    seeds = DEVELOPMENT + HELD_OUT
    fedavg = indexed([r for r in rows if r["condition"] == "archived_fedavg_inbounds_free"], seeds, "FedAvg")
    fltrust = indexed([r for r in rows if r["condition"] == "archived_fltrust_inbounds_free"], seeds, "FLTrust")
    differences = np.array([rate(fltrust[s], "raw_asr") - rate(fedavg[s], "raw_asr") for s in seeds])
    # Enumerate all ordered seed resamples. Five seeds give only 5**5 samples.
    bootstrap = [np.mean(sample) for sample in product(differences, repeat=len(seeds))]
    return fltrust, {
        "trigger": "inbounds_free",
        "seeds": list(seeds),
        "fltrust_minus_fedavg_raw_asr": float(differences.mean()),
        "paired_bootstrap_95_percent_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "exact_two_sided_wilcoxon_p": float(wilcoxon(differences, method="exact").pvalue),
    }


def review_robustness(path, baseline):
    compared = []
    for seed, row in sorted(supplied(path, ROBUSTNESS_COLUMNS).items()):
        archived = baseline[seed]
        if row["baseline_run_id"] != archived["run_id"]:
            raise ValueError(f"Incorrect matched baseline run for seed {seed}")
        raw_asr = rate(row, "raw_asr")
        delta_asr = rate(row, "delta_asr", lower=-1.0)
        detection_auc = rate(row, "detection_auc")
        macro_f1 = rate(row, "macro_f1")
        clean_asr = rate(archived, "raw_asr") - rate(archived, "delta_asr", lower=-1.0)
        if not isclose(raw_asr - delta_asr, clean_asr, rel_tol=0.0, abs_tol=0.000005):
            raise ValueError(f"Reported ASR and delta ASR do not use the matched clean control for seed {seed}")
        exclusions, rounds = count(row, "honest_exclusions", "honest_client_rounds")
        if rounds != int(archived["honest_client_rounds"]):
            raise ValueError(f"Honest-client exposure does not match the archived baseline for seed {seed}")
        compared.append({
            "seed": seed,
            "artifact_id": row["artifact_id"],
            "baseline_run_id": row["baseline_run_id"],
            "raw_asr": raw_asr,
            "raw_asr_change": raw_asr - rate(archived, "raw_asr"),
            "delta_asr": delta_asr,
            "detection_auc": detection_auc,
            "detection_auc_change": detection_auc - rate(archived, "detection_auc"),
            "macro_f1": macro_f1,
            "macro_f1_change": macro_f1 - rate(archived, "macro_f1"),
            "honest_exclusions": exclusions,
            "honest_exclusion_rate": exclusions / rounds,
            "honest_exclusion_rate_change": (exclusions - int(archived["honest_exclusions"])) / rounds,
        })
    return {"status": "ready_for_provenance_review", "held_out_results": compared}


def review_detector(path):
    compared = []
    for seed, row in sorted(supplied(path, DETECTOR_COLUMNS).items()):
        attack_auc, control_auc = rate(row, "attack_auc"), rate(row, "control_auc")
        poisoned_alerts, poisoned_rounds = count(row, "poisoned_alerts", "poisoned_client_rounds")
        honest_alerts, honest_rounds = count(row, "honest_alerts", "honest_client_rounds")
        clean_alerts, clean_rounds = count(row, "clean_alerts", "clean_client_rounds")
        if clean_rounds != honest_rounds + poisoned_rounds:
            raise ValueError(f"Unmatched total client-round exposure for seed {seed}")
        auc_gate = attack_auc >= 0.75 and 0.40 <= control_auc <= 0.60 and attack_auc - control_auc >= 0.15 - 1e-12
        compared.append({
            "seed": seed,
            "artifact_id": row["artifact_id"],
            "attack_auc": attack_auc,
            "control_auc": control_auc,
            "auc_gate_met": auc_gate,
            "poisoned_alerts": poisoned_alerts,
            "poisoned_client_rounds": poisoned_rounds,
            "honest_alerts": honest_alerts,
            "honest_client_rounds": honest_rounds,
            "clean_alerts": clean_alerts,
            "clean_client_rounds": clean_rounds,
        })
    return {"status": "ready_for_provenance_review", "auc_gate_met": all(r["auc_gate_met"] for r in compared),
            "held_out_results": compared}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/phase3-fltrust-evidence.csv"))
    parser.add_argument("--robustness", type=Path)
    parser.add_argument("--client-detector", type=Path)
    args = parser.parse_args()
    baseline, comparison = archived_comparison(read_csv(args.archive))
    pending = {"status": "awaiting_independent_evidence", "required_seeds": list(HELD_OUT)}
    result = {
        "archived_static_comparison": comparison,
        "defense_aware_robustness": review_robustness(args.robustness, baseline) if args.robustness else pending,
        "client_detector": review_detector(args.client_detector) if args.client_detector else pending,
        "guide_approval": "requires_guide_decision",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
