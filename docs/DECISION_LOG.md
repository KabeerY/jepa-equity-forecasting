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

## Cross-platform runtime — December 26, 2026

Temporary input-inspection snapshots own their memory mappings and close them before returning or raising an error. This also supports sealed input classes without changing their forecasting calculations. Export API paths use forward slashes independently of the host filesystem.

Process-memory reporting is optional telemetry. Use native Windows counters or Unix resource counters, normalise new measurements to bytes, and report null when unavailable. Existing archived run metadata is retained as recorded. These changes do not alter model inputs, losses, weights or saved research results.

The launcher uses the active Python interpreter, starts Windows command scripts through their command processor, and stops the process trees it owns using the platform's supported mechanism. Windows directory-redirection tests use junctions to avoid requiring symbolic-link privileges. CI exercises the portable Python suite on Windows and Ubuntu; the documented setup uses Python 3.12.

Revisit these choices if native platform tests expose leaked mappings, incorrect memory units, changed forecast values or export paths escaping the project directory.

## Recording future decisions

For a scientific change, record the target, information cutoff, controls, selection rule, evaluation population and evidence that would reverse the decision. For an engineering change, record the behaviour and affected contracts. Link the corresponding protocol, tests or readout.
