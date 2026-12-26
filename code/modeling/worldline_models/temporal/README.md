# Temporal forecast-revision experiment

The first temporal system has shared per-asset GRU encoders, a separate context GRU, a pooled
cross-asset view and initial/revised Gaussian return heads. It is an experimental predictive
state model, not a validated world model or an economic identity detector.

## Frozen comparison

`config/modeling/temporal_revision_v1.json` specifies 512 sessions, eight-session patches, width
32, 30 full training epochs, batch size 64, AdamW with learning rate 0.0005 and weight decay 0.001,
and three matched seeds. All eligible fitting dates are used. Each patch passes the individual
values, masks and missing-observation ages through a learned projection; it is not a block mean.
The input normalization sees unique observed sessions in fitting histories only. Asset identity
embeddings distinguish the eight instruments; static identity cannot satisfy the date-centered
variance penalty.

All arms have identical parameterizations. A uses initial pinball loss; B uses the mean of initial
and revised pinball losses; C adds forward latent prediction to A; D adds initial/revised forward
latent prediction to B. The same date-centered variance floor penalty applies to every arm.
JEPA predicts an EMA encoder's state for **only the five disjoint future sessions**, using
stop-gradient teacher targets during training. There is no same-session indicator reconstruction
or masking pretext task in this first temporal comparison. This is a controlled JEPA candidate,
not a claim to have invented a new JEPA objective.

The head starts exactly at zero mean and EWMA risk. Learned mean corrections are bounded to
two EWMA risk units and log-scale corrections to ±1.5. These are declared stability assumptions,
not calibrated guarantees. Selection includes epoch zero; choosing it is explicitly reported as
an untrained EWMA fallback. Full fitting still runs the declared budget for each arm, and the
minimum selection-loss checkpoint is retained. A/C select on initial pinball; B/D select on
revised pinball. Every arm subsequently receives equal-budget frozen-state revision heads, so
the initial-only arms are not evaluated through untrained revision decoders.

Each frozen-state head control trains for 20 epochs. The history-rescue comparison has the same
head capacity and also receives causal raw-history summaries; in the state-only control those
extra inputs are zeroed. If rescue helps, the compressed state/head combination has not exhausted
the usable information in that history view. A separate three-seed B control re-encodes the full
history plus the permitted context-only update row. It never receives target-ETF t+1 observations.

The joint law remains Gaussian with training-only shrinkage correlation, shared across arms;
the model learns conditional means and scales. This does not establish nonlinear dependence,
coherent price paths, calibrated tail risk or trading profitability. Scores and baskets/spreads
use the baseline harness's identical target and support contracts.

## Component comparisons

After the four-arm comparison, selection-period means choose the B/D incumbent, requiring at
least 1% improvement to promote JEPA. One common-seed screen then compares no peer interaction,
set attention, a causal TCN, causal attention and 64-session history. Each gets the same 30-epoch
budget as that seed's incumbent. Candidates crossing the 1% selection threshold receive the
remaining two seeds. This is a bounded screen; a single-seed failure is not a universal claim
that the model class fails in finance. No component is chosen using diagnostic-period outcomes.

The 64-session run uses the same eligible origins but recomputes its normalizer and EWMA scale
from its permitted shorter histories. It therefore measures the complete history restriction,
not solely the effect of GRU token count. Component winners are not automatically combined;
their interaction would require a separately frozen integration comparison.

The four-arm parents are frozen before diagnostic scoring. Calibration 2021 is excluded from
training, selection, forecast exports and evaluation. Later historical diagnostics remain
exploratory, because the project has already inspected those periods. Bootstrap intervals
average matched-seed losses per date before resampling date blocks; seeds are not independent
market histories.

## Commands

Run from the project root, using `.venv/bin/python` on the current Mac:

```sh
python -m worldline_models.cli profile-temporal \
  --config config/modeling/temporal_revision_v1.json \
  --output-dir artifacts/research/temporal_revision_v1/profile
python -m worldline_models.cli run-temporal-suite \
  --config config/modeling/temporal_revision_v1.json \
  --output-dir artifacts/research/temporal_revision_v1/local_suite --device cpu
```

Use `--core-only` for the four-arm and head-control suite without component screens. Individual
runs use `train-temporal --arm D --seed 29092026` with the same config/output arguments.
`--stop-after-steps N` intentionally saves a recoverable interruption. Repeat with `--resume`
to continue or verify completed runs. `evaluate-temporal --dataset ... --run ...` scores selection;
add `--allow-exploratory` for historical diagnostics.

Main training saves model, EMA teacher, optimizer, epoch/batch permutation and cursor, NumPy,
PyTorch and device random state, fitted normalizer, config and data/code identity. Checkpoints
are atomic. There is no scheduler or AMP scaler in this FP32 fixed-learning-rate comparison.
Tests verify exact CPU continuation, including interruption at an epoch boundary. Mid-head-control
interruption restarts only that small deterministic frozen-head fit. Cross-device/version
continuation is deliberately rejected pending a separate parity audit; fresh CUDA runs are
supported by ordinary PyTorch operations but have not yet been executed.

Source changes invalidate resume/evaluation identities. Preserve the source snapshot with every
finished run. Only load trusted local checkpoints. The baseline harness and old M1/M2 checkpoints
are independent of this new package.
