# Technical decisions

This record summarises the choices that define the delivered system. Detailed methods and stopping points are retained in the [experiment history](../experiments/HISTORY.md) and dated readouts.

## Historical proposals and implemented models

The early six-module design is historical context. Components such as graph-based relations and alternative sequence models are not treated as delivered features merely because they appeared in a proposal. A more complex method must improve a matched comparison on common support before receiving scientific credit.

## Information and evaluation boundaries

Inputs carry observation and availability information. Fits, calibration choices and evaluations use their declared chronological and issuer splits. Teacher access to completed future packets is restricted to training. Historical current-constituent samples and source-cache limitations are disclosed rather than described as fully point-in-time index histories.

Changes to targets, support, clocks or correction rules require a new protocol and versioned outputs. They must not be spliced silently into an existing result.

## Saved forecast models — November 2026

Keep the JEPA, PCA-ridge and corrected hybrid as separate predictors. The simpler reference remains part of the application and evaluation. The selected delivery retains its original model identifiers, transformations, calibration and source manifests; internal `worldline_*` names are preserved for compatibility.

Clicking Predict runs the saved models. It does not update their learned weights. A new forecast origin requires newer admitted input information; repeatedly using the same snapshot does not create new prospective evidence.

## Attribution study — November 30, 2026

Separate changes in the forecast mean from changes in spread and shape. In the matched study, all neural models receive a common mean; JEPA and direct supervision exchange spread and shape, while fixed-target training remains a separate comparator.

The annual correction improved normalized CRPS by 3.02% relative to the original JEPA. Its 0.27% improvement over PCA-ridge remained uncertain. These findings do not establish that the JEPA objective itself outperformed matched supervision. Preserve the paired comparisons, uncertainty intervals and negative conclusions.

## Monitoring claims

Keep response-change monitoring separate from the delivered forecasting claim. A residual or latent mismatch does not establish an economic identity change. Failed qualification and power checks remain part of the research record.

## Application and research boundaries

The dashboard presents supported companies, historical prices, saved forecast distributions, input inspection and research explanations. Support comes from the selected model's input-only eligibility gate. Saved examples must match their source and date. Synthetic illustrations, historical replays and real saved forecasts must be labelled distinctly.

The backend owns data qualification and inference; research packages can run independently of the interface. Generated exports stay under the local `exports/` directory.

## Source distribution and reproducibility — December 25, 2026

Release original project code and associated technical documentation under MIT. Preserve third-party notices and keep financial datasets, trained tensors, credentials and personal administrative material outside Git.

Retain all 25 study records, including negative and superseded findings. Some historical bulk assets are no longer available; [reproduction limits](../experiments/RETENTION.md) describe this explicitly. Personal absolute paths in public historical metadata are normalised for portability; original records and their hashes remain in the local audit archive. Numerical results and original run seals are not rewritten to imply a new scientific replay.

## Historical source maintenance — December 25, 2026

Keep scientific implementations, configurations and result snapshots in the source release. Replace administrative file references with maintained study records and keep reporting output under the relevant run or documentation directory. Original run seals and their original source snapshots remain separate historical evidence; maintenance of the public source is not a new experiment or a claim that every historical hash seal was rerun. Saved model tensors, inputs and numerical results remain unchanged.

## Runtime resource ownership

Input-inspection requests own and release their temporary file mappings. Export references use forward slashes and remain confined to the project export directory. The launcher uses its active Python interpreter and the host operating system's process-management mechanism.

Read-only progress monitoring compares JSON contents and retains the last complete snapshot during incomplete writes. Optional process-memory telemetry uses native counters and reports bytes, or null when unavailable. Saved research metadata retains its recorded values. Platform-native regression tests cover file ownership, path confinement, process lifecycle and measurement units. Revisit these choices if those contracts change.

## Paired response target windows

Response-law evaluation selects the 20-session target packet before centering and factor contraction. Paired lead and conditional evaluations of the same packet use a common tensor shape and contiguous layout. Exact equality remains the contract for both historical company-response implementations; regression checks cover multiple leads and copied or viewed packets. Revisit this contract only if a future protocol deliberately changes the target window or response law. Saved experimental outputs and their original run seals remain unchanged.

## Issuer-isolated peer aggregation

Historical company-response encoders aggregate eligible other issuers directly. Apply the presence, fit-asset and issuer-exclusion masks before summation. Subtracting an excluded issuer's contribution from a full total can leave rounding residue that depends on that issuer's values.

The mathematical peer mean, parameter shapes and saved state dictionaries are unchanged. Regression checks require exact exclusion of the target security, sibling securities, absent assets and non-fit assets; a change to an eligible peer must remain observable. A cohort containing only one issuer has a zero peer summary. Both historical company-response implementations obey this contract.

This is source maintenance, not a new financial experiment or replay. Saved weights, numerical results and original run seals remain unchanged. The pairwise eligibility mask uses quadratic memory in cohort size; no new full-universe throughput claim is made. Revisit the implementation if measured cohort-scale memory requires an alternative, while preserving the same exclusion tests.

## Recording future decisions

For a scientific change, record the target, information cutoff, controls, selection rule, evaluation population and evidence that would reverse the decision. For an engineering change, record the behaviour and affected contracts. Link the corresponding protocol, tests or readout.
