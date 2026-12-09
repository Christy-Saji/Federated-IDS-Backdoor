# Phase 3 evidence and scope review

The submission package documents the original CIC-IDS2017 benchmark and the completed defensive audits. The guide still needs to decide whether these results, including the negative detector result, satisfy the extension requirement. [Phase 3 report](phase3-report.md) · [Scope issue #3](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/3)

## Evidence ready for review

- In the archived static `inbounds_free` benchmark, FLTrust lowered mean raw attack success by 18.2 percentage points relative to FedAvg across five paired seeds. The exact two-sided Wilcoxon test returned p = 0.0625. The effect estimate is informative, and the test does not meet the 0.05 criterion with five seed pairs.
- The held-out alert audit measures FLTrust's existing client score. The clean-reference detector has a measured honest-client false-alarm result and an inconclusive global-model pilot. Its sensitivity on poisoned client submissions remains an open question.

The guide can approve the measured scope and list the two unanswered questions as future work, or require independent evaluation evidence before sign-off. Record the decision, team responsibilities, and deadline in issue #3.

## Assess independent aggregate results

The following command reports the archived comparison and marks any missing inputs. It reads CSV summaries only and does not train a model.

```bash
python -m scripts.gates.phase3_evidence
```

Supply one row for seed 3 and one for seed 4 for each available study. `artifact_id` identifies the independently retained evaluation record. Before interpreting the output, verify that the evaluator used matching test splits, dataset, model, trigger condition, client population, and aggregation settings. The validator checks the supplied summaries for consistency. The evaluator's records must establish provenance and comparability.

**FLTrust robustness, issue #5**

```csv
seed,baseline_run_id,artifact_id,raw_asr,delta_asr,detection_auc,macro_f1,honest_exclusions,honest_client_rounds
```

Use the `archived_fltrust_inbounds_free` run ID for the corresponding seed in the [per-seed evidence table](../results/phase3-fltrust-evidence.csv). Enter values as fractions and counts and preserve at least six decimal places for raw ASR and ΔASR. The report checks the matched clean control and gives per-seed changes against the original FLTrust condition. Review detection, attack success, honest exclusions, and task utility together. [Robustness issue #5](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/5)

**Client detector, issue #8**

```csv
seed,artifact_id,attack_auc,control_auc,poisoned_alerts,poisoned_client_rounds,honest_alerts,honest_client_rounds,clean_alerts,clean_client_rounds
```

Use scores from the proposed client-model detector at its frozen development settings. In the matched attack-free control, compute the control AUC by treating the corresponding client IDs as a comparison group while all clients train honestly. The AUC criteria on each held-out seed are at least 0.75 on the poisoned condition, 0.40–0.60 on the attack-free control, and at least 0.15 between them. Review the alert counts separately to assess the operating point. [Client detector issue #8](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/8)

```bash
python -m scripts.gates.phase3_evidence --robustness robustness.csv --client-detector client-detector.csv
```

Either input can be supplied on its own. An internally consistent report marks the result ready for provenance review. Scientific conclusions and issue closure require the underlying evaluation record and the guide's scope decision.
