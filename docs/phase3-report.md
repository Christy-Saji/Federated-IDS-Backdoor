# Federated intrusion detection Phase 3 report

The CIC-IDS2017 experiments show that trigger realism changes the defense verdict. FLTrust reduced attack success in the archived `inbounds_free` benchmark, while the existing Neural Cleanse threshold detected none of the archived poisoned models. Clean FLTrust runs further show that stronger client data skew can reduce model utility without triggering client exclusions.

## Archived FLTrust benchmark

The benchmark used a NumPy MLP, 60,000 training rows, ten clients, four malicious clients, 20 rounds, and Dirichlet α = 0.5. Means below are over five seeds. Honest-client exclusions count client-rounds, so the same client can contribute in more than one round.

| Condition | Accuracy | Macro-F1 | Raw ASR | ΔASR | Detection AUC | Honest-client exclusions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg, `inbounds_free` | 0.971 | 0.591 | 0.553 | 0.361 | — | 0 / 600 |
| FLTrust, `inbounds_free` | 0.964 | 0.560 | 0.372 | 0.179 | 0.863 | 30 / 600 |
| Attack-free FedAvg | 0.973 | 0.603 | — | — | — | 0 / 1,000 |
| Attack-free FLTrust | 0.966 | 0.564 | — | — | — | 67 / 1,000 |

FLTrust lowered mean raw ASR by 18.2 percentage points in this benchmark. Macro-F1 was 0.031 lower than FedAvg, and FLTrust excluded honest clients in 5% of honest client-rounds. Attack-free FLTrust excluded honest clients in 6.7% of client-rounds across five seeds. Its clean macro-F1 was 0.039 lower than clean FedAvg. Robustness against a defense-aware adversary remains unmeasured. [Per-seed comparison](../results/phase3-fltrust-evidence.csv) · [Archived detection report](../results/baselines/detection_report.csv) · [Archived prevention report](../results/baselines/prevention_report.csv)

The exact two-sided paired Wilcoxon test for the five raw ASR differences gave p = 0.0625. The exploratory 95% percentile interval from resampling seed pairs was −24.8 to −10.4 percentage points for FLTrust minus FedAvg. The test did not meet the 0.05 significance criterion. [Statistical and evidence review](../results/phase3-evidence-review.json)

## Neural Cleanse operating point

The stored threshold of 13.5542 was calibrated on clean seeds 0–9. On the ten archived clean and poisoned model pairs from seeds 100–109, AUC was 0.850 and the poisoned model ranked higher in 9 of 10 pairs. At the stored threshold, the detector flagged 0 of 10 poisoned models and 0 of 10 clean models. Sample sizes are too small to estimate a reliable low false-alarm rate. [Calibration scores](../results/calibration/nc_null.csv) · [Evaluation scores](../results/baselines/nc_roc_inbounds_free.csv)

## Held-out audit on unmodified test flows

Within each seed, the models were evaluated on the same 3,008 labeled intrusion rows from the original test split. The comparison used two recorded FedAvg global models, one clean and one from the archived `inbounds_free` condition, with an attack-free FLTrust reference. The score was the candidate's intrusion miss rate minus the reference miss rate. The threshold was fixed at the largest clean-candidate gap on seeds 0–2, giving 1.56 percentage points.

On seeds 3–4, the poisoned model scored higher than its clean counterpart in both pairs and the pooled AUC was 0.75. Both poisoned candidates scored below the threshold. With 0 of 2 true positives and 0 of 2 false positives, the audit gives no basis to deploy this score as a detector. The comparison used final global checkpoints and two held-out seeds. Client-level validation remains open. [Audit results](../results/phase3-clean-probe.json) · [Audit code](../scripts/baselines/audit_clean_probe.py)

## False alarms on honest client submissions

We evaluated one additional round from each of the five clean FLTrust checkpoints. For each seed, we compared the miss rate of each submitted client model with the server's clean root-data reference on the same 3,008 labeled intrusion rows. The largest gap among 30 honest submissions from seeds 0–2 fixed the cutoff at 36.57 percentage points. At that cutoff, the audit flagged **0 of 20 honest client submissions** on seeds 3–4. This measures false alarms for the two held-out honest federations. The high cutoff and absence of poisoned client submissions leave client-level sensitivity unmeasured. [Honest-client audit results](../results/phase3-honest-client-audit.json) · [Audit code](../scripts/baselines/audit_honest_clients.py)

## Held-out FLTrust client alerts

We replayed archived FLTrust scores in an offline alert audit. We set a cutoff from 600 attack-free client-rounds on seeds 0–2 at a nominal 10% clean alert budget, then applied it unchanged to clean and attacked runs from seeds 3–4. The archive identifies which clients were designated malicious. The alert counts are computed from the saved scores, while the exclusions are the original aggregation decisions. [Per-seed alert audit](../results/phase3-client-alert-audit.json) · [Audit code](../scripts/baselines/audit_client_alerts.py)

| Held-out condition | Malicious alerts | Honest alerts | Recorded malicious exclusions | Recorded honest exclusions | Mean round AUC | Final raw ASR | Final macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Attack-free | — | 37 / 400 | — | 21 / 400 | — | — | 0.561 |
| `inbounds_free` | 88 / 160 | 12 / 240 | 82 / 160 | 5 / 240 | 0.855 | 0.414 | 0.565 |
| `oob_999` | 15 / 160 | 25 / 240 | 5 / 160 | 17 / 240 | 0.476 | 1.000 | 0.560 |

On `inbounds_free`, the alert rule identified 55% of malicious client-rounds and alerted on 5% of honest client-rounds. In the attack-free runs, it alerted on 9.25% of honest client-rounds. Detection AUC fell to 0.476 on `oob_999`, even with the same cutoff and score orientation. ASR and macro-F1 describe the original trained models. The offline alerts did not change any model or aggregation decision.

This audit validates FLTrust's existing client score on labeled archived submissions. The archive contains no poisoned per-client checkpoints for evaluating the new clean-reference detector and no defense-aware runs for measuring adaptive robustness. [Client detector issue](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/8) · [Robustness issue](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/5)

## Clean-training comparison

The small clean-training study used three seeds per condition, six honest clients, eight rounds, 2,996 sampled training rows (including 300 reserved for FLTrust), and 749 test rows. All conditions used FLTrust. The shorter schedule and smaller data sample limit comparisons with the archived benchmark.

| Model | Dirichlet α | Mean accuracy | Mean macro-F1 | Honest-client exclusions |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.5 | 0.564 | 0.509 | 0 / 144 |
| MLP | 0.1 | 0.348 | 0.298 | 0 / 144 |
| TabTransformer | 0.5 | 0.528 | 0.423 | 1 / 144 |

Stronger skew reduced the MLP's mean macro-F1 by 0.211 while the exclusion count stayed at zero. This indicates that honest-client exclusions alone miss a substantial change in clean-model performance in these runs. The TabTransformer comparison also depends on the chosen compact architectures and short training schedule. [Clean-training run index](../results/phase3-clean-controls.csv)

## Scope and prior work

Pignati evaluated domain-constrained backdoors against federated IoT intrusion detection on CIC-IDS2017 and UNSW-NB15 under several partition settings. The present study makes a narrower empirical contribution about trigger-dependent defense rankings, detector calibration, and honest-client outcomes. Its measurements are in feature space on the original CIC-IDS2017 release. Packet-level traffic modifications, other datasets, and defense-aware attacks remain outside the measured conditions. [Pignati thesis](https://hdl.handle.net/10589/234683)

The submission presents the measured benchmark and defensive audits, including the negative results. The scope decision is whether to accept those results as the extension or require new evidence for the two open research questions. Guide approval, team assignments, and the deadline remain open. [Scope review](https://github.com/Christy-Saji/Federated-IDS-Backdoor/issues/3)

The [evidence review guide](phase3-evidence-review.md) records the scope decision and describes how to check independently supplied results without retraining or changing the archived baselines.
