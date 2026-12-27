# Recording and maintaining experiments

The permanent record is a protocol, executable code/config, source manifests, immutable run outputs, a result readout and a decision. A chat, a directory name or a promising diagram is not sufficient evidence of a completed experiment.

## Find previous work first

Start at [the catalogue](../../experiments/README.md) and its [detailed history](../../experiments/HISTORY.md). The IDs track the research sequence and distinguish completed work from design-only studies. Use the [inventory](../../experiments/run_inventory.json) for all code units, JSON configs, readout directories, proposals and local artifact namespaces. Nested namespaces and copied checkpoints overlap; do not add their file counts into a unique-model total.

## Propose and freeze

Copy [the template](../../experiments/TEMPLATE.md) into a new dated proposal directory. Define prediction time, available information, universe/target/estimand, chronological fit/selection/calibration/evaluation support, baseline and negative controls, seed pairing, practical-gain gate, uncertainty method, budget and kill/stop-review rule. Distinguish a constructed proof, synthetic probe, retrospective financial study and prospective test.

Version the config and source manifests. Put new artifacts in a new immutable namespace, not an old release directory. Record code, source and config hashes before the primary evaluation. No same-period head search or retrospective winning seed may be relabelled as a prespecified comparison.

## Execute and capture

Save exact command/environment/hardware, start/end time, seed list, eligible rows/issuers/calendar dates, fit/teacher/head update counts, checkpoints and logs. Record interrupted/resumed runs and whether weights were reused. Millions of company-day rows, multiple seeds and many overlapping portfolios are not millions of independent market regimes.

Protect information cutoffs and filing/source vintages. Keep missing values masked. Never silently use today's constituents/classifications in a historical claim, or use a completed future packet as a serving input. The numerical 2021 gap and earlier raw-read disclosures remain part of the existing studies' contracts.

## Evaluate and close

Reproduce parents before interpreting a correction. Use common support and matched/simple controls. Report primary endpoints with paired calendar uncertainty and practical gates; show calibration/width/proper-score tradeoffs. Keep negative results, failed qualification, invalidated output and repairs separate. A post-hoc diagnosis can explain a failure without becoming a newly selected model.

Write the scientific conclusion and exact limits into a readout. Append `docs/DECISION_LOG.md`; update `experiments/studies.json`; run `make catalog` and `make check`. Retain original failed versions and add correction/supersession links. Do not change the serving registry because a diagnostic has the smallest inspected score.

## Reproduce later

Check [artifact availability](../../experiments/RETENTION.md) first. During the authorized December 25 closeout, old fitting arrays and unused weights were retired. The working release and exact attribution scoring inputs remain, while many complete training replays no longer have their original assets. Historical summaries cannot reconstruct them.

Restore the required input-only source and weights by their hashes, read the original run's reproduction instructions, and use its declared software/precision/backend. Verify a small input-only replay before launching anything expensive. Record which checks were actually rerun; a file/hash inventory does not reproduce a training result or establish a new financial claim.
