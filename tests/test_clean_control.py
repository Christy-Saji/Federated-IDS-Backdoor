"""Disabled attacks must leave every client honest, even with stale IDs."""

import unittest
from unittest.mock import patch

import numpy as np

from flids.data.loaders import synthetic_dataset
from flids.fl.server import FederatedServer
from flids.runner import resolve_config, run_id_for


class TestCleanControl(unittest.TestCase):
    def test_direct_server_run_ignores_stale_malicious_clients(self):
        data = synthetic_dataset(seed=0, n_train=200, n_test=40)
        cfg = resolve_config({
            "data": {"n_clients": 2, "min_size": 5},
            "model": {"hidden": [8]},
            "federated": {"rounds": 1, "local_epochs": 1},
        })
        clean_params, clean_history = FederatedServer(data, cfg).run()

        # Simulate a direct caller that changes the config after resolution.
        cfg["attack"] = {**cfg["attack"], "malicious_clients": [0], "poison_ratio": 0.5}
        server = FederatedServer(data, cfg)
        with patch("flids.fl.client.poison_split") as poison:
            params, history = server.run()

        poison.assert_not_called()
        self.assertFalse(server.malicious_mask.any())
        np.testing.assert_array_equal(params, clean_params)
        self.assertEqual(history, clean_history)

    def test_runner_hashes_the_effective_clean_config(self):
        raw = {"attack": {"enabled": False, "malicious_clients": [0]}}
        fixed = resolve_config(raw)
        self.assertEqual(fixed["attack"]["malicious_clients"], [])
        self.assertEqual(run_id_for(fixed), run_id_for(resolve_config({})))
        self.assertEqual(raw["attack"]["malicious_clients"], [0])

        raw["attack"]["enabled"] = True
        self.assertEqual(resolve_config(raw)["attack"]["malicious_clients"], [0])
