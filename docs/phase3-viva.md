# Federated IDS viva and demo notes

Use these notes with the [Phase 3 viva deck](phase3-viva.pptx). Each section gives the evidence to show and a short speaking cue.

## Why trigger realism matters

Show the archived FLAME AUC of 0.227 on `oob_999` and FLTrust AUC of 0.863 on `inbounds_free`, with both trigger names visible. Explain that an out-of-range test input can produce the target class even on a clean model. State that the realistic rung constrains flow features and that the study is in feature space.

## What FLTrust achieved

Show the paired FedAvg and FLTrust results for `inbounds_free`. Raw ASR fell from 55.3% to 37.2% across five seeds, while FLTrust excluded honest clients in 30 of 600 honest client-rounds. Explain that detection AUC measures ranking, ASR measures the backdoor outcome, and client exclusions measure the aggregation decision.

For the held-out alert check, report 88 of 160 malicious client-rounds alerted on `inbounds_free` and 15 of 160 on `oob_999`. The attack-free control produced 37 alerts across 400 honest client-rounds. These alerts were computed offline, and the historical models and aggregation decisions stayed fixed.

## A high AUC can still produce zero alerts

Show the Neural Cleanse archived AUC of 0.85 next to 0 of 10 poisoned models flagged at its calibrated threshold. Explain why the threshold was frozen before evaluating disjoint seeds. Report the clean denominator as well: 0 of 10 clean models were flagged.

For the unmodified-flow audit, show 0 of 2 poisoned checkpoints flagged at the frozen threshold. Both poisoned global checkpoints ranked above their matched clean counterparts. The small sample and the use of final global checkpoints limit the claim.

If asked about client-level validation, report that the clean-client audit flagged 0 of 20 honest submissions across two held-out seeds. The cutoff was 36.57 percentage points above the clean reference miss rate. The audit measured false alarms on honest submissions and left poisoned-client sensitivity open.

## Stronger skew lowered clean-model utility

Show the MLP clean-control macro-F1 values of 0.509 at α = 0.5 and 0.298 at α = 0.1. Both settings had zero exclusions across 144 client-rounds. Add the compact TabTransformer result of 0.423 macro-F1 and one exclusion across 144 client-rounds. State that this was a small eight-round clean-training study on three seeds per setting.

## Dashboard demo

1. Start the dashboard with `python -m flids.dashboard`.
2. Open **Recorded runs** and select record `188f94a8db23`. Read the attack-free banner showing six honest-client exclusions across 200 client-rounds.
3. Open the clean MLP pilot records `6e9dc81bf7c6` and `43c5dd1e8ba9`. Show that both have zero exclusions while their utility differs. Return to the [report](phase3-report.md) for three-seed averages.
4. Explain that the archived attack benchmark and new clean runs answer different questions. Keep the trigger and the client mix visible whenever presenting ASR.

## Questions to prepare for

- **Why report ΔASR?** It accounts for how often an unpoisoned model already predicts the target with the same feature-space trigger.
- **Did FLTrust eliminate the backdoor?** The archived benchmark shows a reduction from 55.3% to 37.2% raw ASR and 17.9 percentage points of remaining ΔASR.
- **Does the skew result generalize to a defense-aware adversary?** The skew experiment used honest clients. The defense-aware question remains open.
- **What can be claimed as research scope?** The project compares defenses under different feature-space trigger constraints and evaluates calibration and honest-client outcomes. Pignati's prior work already covered domain-constrained backdoors in federated IoT IDS.
