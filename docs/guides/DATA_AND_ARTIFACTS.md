# Data and model assets

Version source code, configurations, compact score summaries, data dictionaries and provenance manifests. Keep downloaded datasets, trained tensors, large intermediate arrays, credentials and generated runtime records outside Git.

## Inputs and source terms

The project uses company price/activity histories, market proxies and dated SEC financial data. Research also includes separate event-study and constructed-data experiments. Each study defines its own information cutoff, target, support and transformations; these populations are not interchangeable.

The MIT license covers original project code and associated technical documentation. It does not grant rights to third-party datasets, publisher templates, logos or separately distributed model assets. Follow the original provider's terms when obtaining or sharing those materials. See [primary sources](../../references/README.md) and [third-party notices](../../NOTICE.md).

## Study assets

Use a versioned namespace such as `artifacts/research/<study>_<date>_<version>/`. Record configuration, source identity, availability clocks, seeds, code/data hashes and selection rules. Preserve original seals and corrections. A new run with different data is a new run.

Some historical fitting arrays and checkpoints are no longer retained. Read [reproduction limits](../../experiments/RETENTION.md); a source checkout alone cannot reproduce every numerical result.

Historical metadata in the public source uses portable paths in place of personal machine paths. Original records remain in the local audit archive; their seals refer to those original bytes. Path normalisation does not change recorded numerical values or establish a fresh replay.

## Local outputs

Keep datasets in `data/`, model/run assets in `artifacts/`, saved application exports in `exports/` and temporary verification products in `output/`. Installed environments and build outputs are disposable and ignored. Git is not a backup for ignored assets.
