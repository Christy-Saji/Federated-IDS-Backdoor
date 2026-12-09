"""Measure clean-reference false alarms on genuine, honest client submissions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from flids.fl.server import FederatedServer
from flids.runner import _load_data
from scripts.baselines.audit_clean_probe import DEVELOPMENT, HELD_OUT


def summarize(scores):
    threshold = max(score for seed in DEVELOPMENT for score in scores[seed])
    held_out = [
        {"seed": seed, "honest_clients": len(scores[seed]),
         "flagged": sum(score > threshold for score in scores[seed])}
        for seed in HELD_OUT
    ]
    return {
        "calibration_seeds": list(DEVELOPMENT),
        "calibration_clients": sum(len(scores[seed]) for seed in DEVELOPMENT),
        "threshold": threshold,
        "held_out": held_out,
        "false_positives": sum(row["flagged"] for row in held_out),
        "evaluated_honest_clients": sum(row["honest_clients"] for row in held_out),
    }


def score_clients(run, seed):
    with (run / "config.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    attack = cfg["attack"]
    if (cfg["seed"] != seed or cfg["federated"]["aggregator"] != "fltrust"
            or attack["enabled"] or attack["malicious_clients"]):
        raise ValueError(f"Expected a matched clean FLTrust checkpoint for seed {seed}")
    data = _load_data(cfg, seed)
    server = FederatedServer(data, cfg, seed=seed)
    with np.load(run / "model_final.npz", allow_pickle=False) as archive:
        weights = archive["params"]

    probe = data.X_test[data.y_test != 0]
    if not len(probe):
        raise ValueError(f"Missing labeled intrusion test flows for seed {seed}")
    evaluation_model = server._new_model()
    evaluation_model.set_params(weights + server._server_update(weights))
    reference = float(np.mean(evaluation_model.predict(probe) == 0))

    federated = cfg["federated"]
    scores = []
    for client in server.clients:
        submitted = client.local_train(server.arch, server.model_kwargs, weights,
                                       federated, federated["rounds"], seed)
        evaluation_model.set_params(submitted)
        scores.append(float(np.mean(evaluation_model.predict(probe) == 0)) - reference)
    return scores


def audit(results):
    with (results / "phase3-fltrust-evidence.csv").open(encoding="utf-8", newline="") as index:
        clean = [row for row in csv.DictReader(index) if row["condition"] == "clean_fltrust"]
    expected = set(DEVELOPMENT + HELD_OUT)
    if len(clean) != len(expected) or {int(row["seed"]) for row in clean} != expected:
        raise ValueError("Expected one recorded clean FLTrust run per audit seed")
    scores = {int(row["seed"]): score_clients(results / row["run_id"], int(row["seed"]))
              for row in clean}
    return summarize(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(audit(args.results), indent=2))


if __name__ == "__main__":
    main()
