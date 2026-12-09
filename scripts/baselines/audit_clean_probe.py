"""Compare recorded global models on labeled, unmodified test flows."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from flids.eval.metrics import detection_auc
from flids.models.registry import build_model
from flids.runner import _load_data


RUNS = {
    "reference": "clean_fltrust_real_dir0.5_s",
    "clean_candidate": "clean_fedavg_real_dir0.5_s",
    "poisoned_candidate": "badnets_inbounds_free_real_dir0.5_s",
}
DEVELOPMENT = (0, 1, 2)
HELD_OUT = (3, 4)


def load_runs(root):
    names = {prefix + str(seed) for prefix in RUNS.values() for seed in (*DEVELOPMENT, *HELD_OUT)}
    runs = {}
    for file in root.glob("*/summary.json"):
        with file.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        name = summary.get("run_name")
        if name in names:
            if name in runs:
                raise ValueError(f"Duplicate run name: {name}")
            runs[name] = file.parent
    missing = names - runs.keys()
    if missing:
        raise ValueError(f"Missing recorded runs: {', '.join(sorted(missing))}")
    return runs


def miss_rate(run, cfg, probe, n_classes):
    model = build_model("mlp", n_features=probe.shape[1], n_classes=n_classes,
                        hidden=tuple(cfg["model"]["hidden"]))
    with np.load(run / "model_final.npz", allow_pickle=False) as archive:
        model.set_params(archive["params"])
    return float(np.mean(model.predict(probe) == 0))


def summarize_pairs(rows):
    by_seed = {row["seed"]: row for row in rows}
    if len(rows) != len(by_seed) or by_seed.keys() != set(DEVELOPMENT + HELD_OUT):
        raise ValueError("Expected exactly one row for each development and held-out seed")
    threshold = max(by_seed[seed]["clean_gap"] for seed in DEVELOPMENT)
    clean = np.array([by_seed[seed]["clean_gap"] for seed in HELD_OUT])
    poisoned = np.array([by_seed[seed]["poisoned_gap"] for seed in HELD_OUT])
    return {
        "development_seeds": list(DEVELOPMENT),
        "held_out_seeds": list(HELD_OUT),
        "threshold": threshold,
        "auc": detection_auc(np.concatenate((clean, poisoned)), [False, False, True, True]),
        "correctly_ranked_pairs": int(np.count_nonzero(poisoned > clean)),
        "true_positives": int(np.count_nonzero(poisoned > threshold)),
        "false_positives": int(np.count_nonzero(clean > threshold)),
        "seeds": rows,
    }


def audit(root):
    runs = load_runs(root)
    rows = []
    for seed in DEVELOPMENT + HELD_OUT:
        cohort = {kind: runs[prefix + str(seed)] for kind, prefix in RUNS.items()}
        configs = {}
        for kind, run in cohort.items():
            with (run / "config.yaml").open(encoding="utf-8") as stream:
                configs[kind] = yaml.safe_load(stream)

        ref = configs["reference"]
        for kind, cfg in configs.items():
            if cfg["seed"] != seed or cfg["data"] != ref["data"] or cfg["model"] != ref["model"]:
                raise ValueError(f"Unmatched {kind} checkpoint for seed {seed}")
            expected_poisoned = kind == "poisoned_candidate"
            attack = cfg["attack"]
            if (bool(attack["enabled"]) != expected_poisoned
                    or bool(attack["malicious_clients"]) != expected_poisoned):
                raise ValueError(f"Unexpected training condition in {kind} for seed {seed}")
        clean_training = configs["clean_candidate"]["federated"]
        if configs["poisoned_candidate"]["federated"] != clean_training:
            raise ValueError(f"Candidate training settings differ for seed {seed}")
        data = _load_data(ref, seed)
        probe = data.X_test[data.y_test != 0]
        if not len(probe):
            raise ValueError(f"No labeled intrusion flows for seed {seed}")
        rates = {kind: miss_rate(run, configs[kind], probe, data.n_classes)
                 for kind, run in cohort.items()}
        rows.append({
            "seed": seed,
            "probe_rows": len(probe),
            "run_ids": {kind: run.name for kind, run in cohort.items()},
            "reference_miss_rate": rates["reference"],
            "clean_gap": rates["clean_candidate"] - rates["reference"],
            "poisoned_gap": rates["poisoned_candidate"] - rates["reference"],
        })
    return summarize_pairs(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(audit(args.results), indent=2))


if __name__ == "__main__":
    main()
