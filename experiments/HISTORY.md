# Research history

Generated from `studies.json`. Edit the curated record, then run `make catalog`. Failed and superseded findings remain visible. Scores from different populations and targets cannot be ranked directly. Read [asset availability](RETENTION.md) before attempting a historical replay.

<a id="e01"></a>
## E01 — August single-session M1 and M2

**Recorded status:** completed engineering. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Question:** could masked tabular JEPA produce a noncollapsed financial representation?

M1-v1 suffered collapse/shortcut problems. M1-v2 repaired much of the representation geometry: effective rank **43.19/64**, residual rank about **43.33**, mean absolute latent correlation **0.086**, and current-state probe mean R² **0.772**. These are meaningful diagnostics of a representation, not forecasting accuracy.

Under the old future-probe protocol, M1's mean R² was about **0.013**, versus **0.240 raw** and **0.236 PCA**. A later audit found the “five-session future volatility” label was actually a 20-session rolling statistic shifted five observations: **15 of 20 returns overlapped the current window**. Other targets had different effective horizons, and split purging was incomplete. The raw-volatility R² around **0.813** was not skill on five entirely unseen sessions.

Correct conclusion: M1 lost under that protocol, but the numbers do not settle whether temporal JEPA can learn a future-relevant state. High effective rank did not rescue the task alignment. M2 screening also did not establish a predictive success; one longer run had low rank around **6.26** and poor future probes. A failed MPS run with nonfinite behavior was preserved.

**Reuse:** loaders, feature lineage, checkpoint mechanics and collapse diagnostics. **Do not reuse blindly:** old fitted normalizers, old future-label interpretation, or the idea that the final encoder must maximize rank.

Code and primary readouts:

- [code/modeling/worldline_models/models.py](../code/modeling/worldline_models/models.py)
- [docs/experiments/E01.md](../docs/experiments/E01.md)

<a id="e02"></a>
## E02 — September mathematical counterexamples and predictive-state reasoning

**Recorded status:** completed constructions. Historical recorded results; numerical campaigns not rerun during repository maintenance.

These were analytical/constructed tests, not market-data JEPA wins.

1. **Representation geometry is insufficient.** A high-rank state can retain predictable nuisance and discard the small component relevant to the actual question. Eigenvalues/rank/correlation are diagnostics, not a substitute for observable task probes.
2. **Marginals and pairwise summaries do not identify a joint law.** A parity construction gave the same lower-order summaries but different joint-loss probabilities. A good individual-stock forecast does not establish basket, spread or tail dependence.
3. **Latent-coordinate amplification can be meaningless.** A nonnormal linear system and equivalent latent rescalings showed that latent norms can change dramatically while observable predictions stay fixed. Latent distance needs an observable interpretation and coordinate controls.
4. **Finite queries have blind spots.** On an 81-point support, preserving a limited set of payoff questions left a nontrivial range for an unqueried outcome. More queries reduced ambiguity, but approximate constraints reopened it. A finite future-question bank is not universal market understanding.
5. **State-only critics can miss discarded history.** Two models output probability 0.5 and both have Brier loss 0.25. One state's head ignores retained predictive information and can improve to 0.09; the other discarded that information and cannot. A critic seeing only the compressed state cannot generally distinguish these failures.
6. **Initial forecast sufficiency is weaker than revision sufficiency.** See the exact example below.

For the revision construction, let exposure `C ∈ {−1,+1}`, an unobserved shock `S`, a later noisy observation `O = S + η`, and outcome `Y = C S + ε`. The parameters were chosen so both states initially attain MSE **1.25**. A state remembering C can revise to mean **0.8 C O**, variance **0.45**; a state forgetting C retains mean zero and MSE **1.25** after the observation. Even its correct compressed-state mixture suffers about **0.313445 nats** expected post-update log-score loss. The forgotten-exposure state can still learn something about magnitude; it is incorrect to say it learns literally nothing from O.

This motivated the strongest early hypothesis: preserve distinctions that become useful **after** new information arrives, even when they do not improve today's marginal forecast. It is a valid constructed mechanism, not yet a demonstrated JEPA advantage on markets.

Code and primary readouts:

- [docs/research_examples/2026-09-18](../docs/research_examples/2026-09-18)
- [docs/research_examples/2026-09-26](../docs/research_examples/2026-09-26)
- [docs/experiments/E02.md](../docs/experiments/E02.md)
- [experiments/results/E02](../experiments/results/E02)

<a id="e03"></a>
## E03 — September ETF joint-dependence experiments

**Recorded status:** completed probe. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Data/design:** SPY, QQQ, IWM, TLT, GLD, HYG, LQD, IYR; **831 non-overlapping five-session targets**; rolling historical scenarios; **19 long-only basket queries**. Individual-asset marginal forecasts were held identical while dependence changed.

**Measured:**

- Removing dependence worsened basket CRPS **2.460%**.
- A simple Gaussian copula differed from historical joint scenarios by only **0.0139%**, with uncertainty spanning zero.
- Volatility scaling helped over the full exploratory history, but deteriorated in the later 2024–2026 slice.
- Simple one-, two- and four-factor dependence structures were competitive over full history; some later-period results were weaker.
- Adding **28 pair-spread queries** exposed errors hidden by long-only baskets. One factor was **0.353% worse** than the full copula; historical joint scenarios were **0.339% better** over the full exploratory sample.

A long-only basket and a long–short spread react differently to correlation. Excess dependence increases some common-loss risks but can reduce spread risk through cancellation. Therefore evaluation questions materially determine which dependence errors are visible.

**Conclusion:** joint outcomes matter, but there was no evidence that a graph, hypergraph or giant neural joint generator was necessary. This was dependence evidence, not stock-direction or JEPA evidence.

Code and primary readouts:

- [docs/research_examples/2026-09-22](../docs/research_examples/2026-09-22)
- [docs/experiments/E03.md](../docs/experiments/E03.md)
- [experiments/results/E03](../experiments/results/E03)

<a id="e04"></a>
## E04 — September 29 temporal ETF revision benchmark

**Recorded status:** completed no neural win. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Object:** initial and revised forecasts of the same disjoint five-session interval. The update deliberately hid the target ETF's newly completed session, using other market/context observations instead. The eight target ETFs were the same broad asset set; permitted update instruments included DIA, XLE, XLK, XLF, XLU, VIX and VIX3M.

**Model:** small temporal GRU, 512-session history, width 32, about **37,986 parameters**, EWMA-anchored Gaussian location/scale and simple dependence. Initial-only versus initial+revision training, with and without EMA future-latent loss. Matched controls included raw/PCA, head repairs, relation/backbone/history tests and re-encoding.

**Scale:** approximately **20 parent fits and 24 head controls**. Main financial split fit through 2018, selection 2019–2020, separately reserved/calibration handling for 2021, later 2022–2026 evaluation. These reserve policies must not be merged with the later strict 2021-exclusion policy.

**Result:** JEPA's average improvement over direct revision training was about **0.23%**, below the declared **1%** practical threshold; uncertainty crossed zero, and matched replacement heads removed the advantage. The neural model beat EWMA during selection but lost later. In 2022, direct-model nominal 80% coverage was about **71.4%**, versus roughly **78.8%** for EWMA. The permitted update stream had little useful incremental information for that continuation target.

**Interpretation:** this rejects meaningful credit for that generic daily-ETF revision recipe, not all forecast revision or all JEPA. The update may be weak; its timing misses the main reaction; risk adaptation fails; the output head matters. The study did not execute TimesFM, Chronos or a genuine Mamba comparison simply because those models were discussed.

Code and primary readouts:

- [code/modeling/worldline_models/temporal](../code/modeling/worldline_models/temporal)
- [code/modeling/worldline_models/revision](../code/modeling/worldline_models/revision)
- [docs/experiments/E04.md](../docs/experiments/E04.md)
- [experiments/results/E04](../experiments/results/E04)

<a id="e05"></a>
## E05 — October 2 response-target constructions

**Recorded status:** completed synthetic probe. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Question:** which future target preserves a learnable exposure–innovation interaction?

Constructed linear, cubic, quintic and erased-exposure mechanisms compared unrestricted/restricted learned targets, fixed summaries, direct prediction and raw interactions. This involved **120 trained fits** plus random-state controls, not a financial benchmark.

On a representative cubic setting, unrestricted future-target MSE was about **1.257**, restricted target **0.2685**, broad fixed target **0.265**, direct **0.2562**, raw interactions **0.2534**, with noise floor **0.25**. Restriction helped the represented mechanism but missed a held-out quintic mechanism. Removing exposure information made the desired interaction unlearnable for every method.

**Lesson:** target design can matter enormously; a narrow target can manufacture apparent success on its own mechanism family. These were CCA-style/constructed representation tests, not an empirical proof of finance-native EMA JEPA novelty.

Code and primary readouts:

- [docs/research_examples/2026-10-02/response_targets](../docs/research_examples/2026-10-02/response_targets)
- [docs/experiments/E05.md](../docs/experiments/E05.md)
- [experiments/results/E05](../experiments/results/E05)

<a id="e06"></a>
## E06 — October response-state v2

**Recorded status:** completed synthetic controls. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Design:** **60 parents and 60 matched heads**, five seeds, widths 4/12. Past/future packets from affine response worlds `Y = A + B U + noise`; compare raw-moment versus response-operator/OLS-coordinate targets, direct/EMA/fixed objectives.

The coordinate choice dominated the auxiliary objective. In one shifted narrow setting, raw-coordinate direct/EMA NLL was approximately **2.919/2.880**, versus **0.8780/0.8777** for operator coordinates. A modest EMA difference in a narrow raw setting did not become a broad win over appropriate controls. A recent eight-observation estimator could beat the stable-trained neural model after a late change.

**Lesson:** a representation can fail because the target coordinates mix environment and mechanism; adaptation training and strong recent statistical controls are necessary. “JEPA versus no JEPA” is not the only causal comparison.

Code and primary readouts:

- [docs/research_examples/2026-10-02/response_state_v2](../docs/research_examples/2026-10-02/response_state_v2)
- [docs/experiments/E06.md](../docs/experiments/E06.md)
- [experiments/results/E06](../experiments/results/E06)

<a id="e07"></a>
## E07 — October 4 sequential adaptation and auxiliary-gradient repair

**Recorded status:** completed synthetic adaptation. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Design:** stable, abrupt and gradual changing response worlds; small GRU state versus an attention/prefix-history model; direct, EMA and fixed objectives; rolling/discounted/BOCPD controls. Main campaign and follow-ups totaled **60 parents, 100 readout fits and 6,105 score rows**. Memory budgets differed between recurrent compressed state and full-history attention, so this was not a universal parameter-efficiency ranking.

Adaptation itself helped materially. A representative stable-trained GRU NLL of **1.238885** improved to **0.997034** with adaptive direct training; adaptive EMA was **0.997071**. Attention direct/EMA were approximately **0.986920/0.986311**. A BOCPD control was **0.931002** in the cited aggregate.

The original auxiliary gradients were very small relative to the supervised objective. A follow-up calibrated the ratio to about **0.25** using fit-only batches after a warm-up. This established that the auxiliary computation was active. It produced tiny, exploratory differences: attention EMA around **0.001332 nats** better than direct, with fixed-target and GRU differences also small. It did not establish a substantial, general JEPA advantage.

**Lesson:** test gradient influence before declaring an objective ineffective; then still demand observable improvement. “The loss exists in code” and “it materially trains the encoder” are different facts. All of this remained synthetic, not financial proof.

Code and primary readouts:

- [docs/research_examples/2026-10-04/sequential_adaptation](../docs/research_examples/2026-10-04/sequential_adaptation)
- [docs/experiments/E07.md](../docs/experiments/E07.md)
- [experiments/results/E07](../experiments/results/E07)

<a id="e08"></a>
## E08 — October real monetary-policy response probe

**Recorded status:** completed real event probe. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Source:** US monetary-policy event data with separate statement and press-conference windows. After eligibility and reserve exclusions, **84 standard-window meetings** supported a split of **32 initial** and **52 evaluated meetings**. Ninety-two complete paired meetings existed before the stricter window selection.

**Clock:** statement approximately 13:50–14:20, conference 14:20–15:30. A combined-window sheet would leak part of the conference target into the predictor. Targets were Treasury yield/futures and dollar responses, not the later ETF return task. Eurodollar/SOFR measurement changes required explicit handling.

Seven simple models with expanding/recency variants gave **14 specifications and 3,640 marginal scores**. Location updates did not improve the mean-only reference; a rate-magnitude scale adjustment showed a small uncertain lead. There were 52 event clusters, not thousands of independent events. No neural model was trained for this probe.

**Conclusion:** explicit events are scientifically clearer than generic end-of-day context, but the available continuation question still did not reveal a strong easy location signal. Event data availability and timing, not just model capacity, matter.

### Other explored but unadopted routes

We considered on-chain lending/liquidation systems, where positions and contract rules may be more observable, and inspected a liquidation-data example. Duplicate/event-index, risk-set and future-join problems meant it was not an immediately usable causal training set. We also considered order-book/agent simulation, explicit contract retrieval, synthetic mechanism transfer and active observation selection. None became the delivered WORLDLINE architecture. They remain research proposals, not hidden completed modules.

---

Code and primary readouts:

- [docs/research_examples/2026-10-04/usmpd_response_probe](../docs/research_examples/2026-10-04/usmpd_response_probe)
- [docs/experiments/E08.md](../docs/experiments/E08.md)
- [experiments/results/E08](../experiments/results/E08)

<a id="e09"></a>
## E09 — November 11 scenario-forecast proposal and anchor-teacher falsification

**Recorded status:** completed constructed falsification. Historical recorded results; numerical campaigns not rerun during repository maintenance.

The proposal compared a direct forecaster with a scenario decomposition:

`P(Y | I) = integral K(Y | F, I) dG(F | I)`.

Here G generates possible market-factor paths and K describes company responses. The initial G sampled historical blocks; K had financial sensitivities and learned corrections held fixed over the simulated path. This was a finite conditional forecasting model, not a learned simulator of all market participants.

An A3 teacher summarized realized future responses near eight common market anchors. Its basic invariance assumption failed. For `Y = beta F`, Gaussian driver variance s² and kernel bandwidth h, a smoothed anchor target can equal:

`T(a) = beta * a * s² / (s² + h²)`.

Changing only the distribution of F changes T although beta stays fixed. An example moved from 0.5 to 0.8 with the same response function. In sampled packets, apparent support/effective sample size did not remove the bias. Local-linear correction behaved better in the simple known-linear case. In a three-factor simulation, shared anchor support could fall sharply and nuisance differences could resemble planted slope changes.

**Lesson:** calling something a “response target” does not make it an estimate of an environment-invariant response function. Conditional estimation, common support and smoothing bias matter. The initial constructed-data implementation generated checkpoints, but these were not real-stock forecast achievements.

#### E09 supplement — The November 12 constructed implementation/capability campaign

Before the WIKI financial pilot, the scenario architecture was evaluated through a complete **constructed-data** implementation and capability comparison. This substantial campaign was distinct from the earlier response-target toy experiments and from the subsequent real-stock fits. It produced **24 saved principal/control checkpoints and 16,500 optimizer updates**, plus ten classical controls. The fixture used 32 simulated assets, four proxies, 26 fit and six held-out fixture issuers; these were not the real Berkshire issuers or financial observations.

The principal arms were **D0**, a direct operational forecast with matched conditional supervision; **A0**, the explicit market-scenario/response decomposition without JEPA; **A1**, a fixed future-CDF target; **A2**, an unconditioned future-packet EMA target; **A3**, the market-anchor-conditioned future-packet EMA target; **A4**, a statistical-prior/residual adaptation; and **A5**, a future-peer/pre-issue-loading auxiliary, with a shuffled-peer control. State-only readout repair, raw-history rescue, full re-encoding, frozen-random features and a deeper GRU supplied additional controls. The original A4 prototype had an unequal expanding-prior history; a separate corrected fit used a fit-frozen prequential ridge prior. Preserve both records instead of treating that prototype as a fair final comparison.

Validation selected ridge: its constructed stress score was **0.708820**, versus D0 **0.733465** and A3 **0.745533**. Replacement heads/history rescue did not establish an A3 advantage over the corresponding direct controls. The fixture was evaluated at stride five; the required contiguous-calendar bootstrap was unavailable, so those scores did not receive a significance claim.

A separate capability test trained D0/A1/A3 on 4,096 independent generated episodes, with 512 independent null-calibration episodes and 512 new episodes per test world. Under a factor-variance change with stable company coefficients, the rolling-beta control false-alerted **3.30%**, A3's conditional slope **19.86%**, and A3's anchored packet **25.07%**. Under a planted coefficient rotation, rolling beta detected **89.36%**, A3's slope **61.57%**, and its packet **52.86%**. Oracle and randomized controls behaved as expected. These are bounded synthetic-mechanism findings, mostly from the prescribed pilot/capability seed, not financial five-seed confirmation. The original full-period historical-data gate was still closed at this stage; later authorization of a narrower WIKI pilot did not retroactively qualify this fixture as market data.

Code and primary readouts:

- [code/modeling/worldline_models/response_v2](../code/modeling/worldline_models/response_v2)
- [docs/experiments/E09.md](../docs/experiments/E09.md)
- [experiments/results/E09](../experiments/results/E09)

<a id="e10"></a>
## E10 — November 12 historical stock-only financial pilot

**Recorded status:** completed baseline selected. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Data:** frozen 32-name historical roster, WIKI-period qualified claims, independent horizon masks. Approximately **49,253 training cases** and **25,100 later scoring cases** across horizons. These are overlapping company/horizon observations, not independent regimes.

**Model/training:** 126-session stock histories, small 16D state, no fully admitted broad-market/volume route in this pilot. DIRECT, FIXED and JEPA, five seeds plus three one-seed input-lag sensitivities: **18 fits, 36,000 updates**. All received the matched 2,000-update budget.

**Results:** validation selected Ridge. Later normalized forecast scores were approximately Ridge **0.724824**, DIRECT **0.736117**, FIXED **0.741747**, JEPA **0.738861**. JEPA did not improve the main comparison. A one-seed lag sensitivity looked more favorable but did not establish a reliable gain. Selected Ridge also failed to beat no-change on point error.

**Verification:** saved checkpoints, score files and sampled input-only replays were checked; 189 tests were recorded at that delivery. This completed a historical pilot, not the broad final system or a trading edge.

Code and primary readouts:

- [code/modeling/worldline_models/response_v2](../code/modeling/worldline_models/response_v2)
- [docs/experiments/E10.md](../docs/experiments/E10.md)

<a id="e11"></a>
## E11 — November 12 shared-market response and intercept diagnosis

**Recorded status:** completed baseline and head diagnosis. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Design:** direct versus scenario-response models, with observed SPY/TLT/credit proxies and matched fixed/JEPA targets; historical/factor/EWMA controls. **24 fits, 48,000 updates**, including lag sensitivities. Support differed from the stock-only pilot, so differences between the two pilots are not a pure market-input ablation.

Validation selected EWMA. Representative later scores: EWMA **0.723162**, rolling factor **0.732803**, direct **0.825499**, unregularized scenario **0.822539**, fixed auxiliary **0.818428**, JEPA **0.819248**. A fixed-factor model scored **0.714737** later, but was not retrospectively made the validation winner. The later sample contained only about 264 origins and a very weak surviving issuer-holdout population.

**A useful frozen diagnostic:** replacing the repeatedly accumulated neural intercept improved JEPA's aggregate score from about **0.819248 to 0.724224**. Twenty-session point error also improved strongly when first-day behavior was retained but repeated later drift removed. This implicated the response head's drift accumulation. It did not prove the encoder was bad or that the post-hoc exchange was a newly validated selected model.

Joint basket/spread gains were also attainable by fixed-target controls. Intervals undercovered, especially at 20 sessions. The lesson was to anchor inappropriate repeated drift, while not permanently preventing all genuine changes in mean or residual uncertainty.

Code and primary readouts:

- [code/modeling/worldline_models/response_v2](../code/modeling/worldline_models/response_v2)
- [docs/experiments/E11.md](../docs/experiments/E11.md)
- [experiments/results/E11](../experiments/results/E11)

<a id="e12"></a>
## E12 — November 13–14 integrated company-response v3 and corrected v3.1

**Recorded status:** completed corrected campaign. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Architecture:** joint temporal company/context encoders, qualified dated filing fields, anchored response heads, optional peer pooling, and a future-packet teacher. M3 pooling existed but was disabled in the chosen comparison. This was an integrated attempt to reconnect forecasting to company-response learning.

An initial filing-enriched batch was stopped when the cache was found to omit 11 original-cohort issuers. Its partial/completed fits remain an incomplete development version. The source was repaired using all 32 SEC histories; concept/duration consistency was added. Price paths and scoring targets stayed fixed, isolating the better filing input.

**Corrected campaign:** **30 parents, six variants, five seeds**, **60,000 forecaster updates**, with separately accounted teacher work and a price-only control. Validation selected EWMA at **0.670915**. Later scoring-period results included EWMA **0.505586**, plain response K **0.513570**, FIXED **0.517676**, MULTI **0.516921**, EMA/JEPA **0.522622**. JEPA was about **1.76% worse than K** on that later comparison and did not beat the other objective controls.

Qualified filings improved the plain response model by roughly **0.9%**. That was a useful modest input lead, not proof that every extra filing field helps.

**Change detection:** the first corrected seed detected only **10/256 planted changes** for JEPA, about **3.9%**; direct/fixed variants also failed their sensitivity gates. Passing a volatility-only false-alert limit did not repair near-zero power.

**Calibration:** selected EWMA's raw 20-session nominal 80% coverage was about **80.5% overall**, but **69.1%** in the early-2018 stress slice. The display-calibrated interval narrowed further and did worse in that slice. An aggregate coverage number hid a regime failure.

**Verification:** 219 regression tests, 117 primary score files, 468 exact score replays and 28 input-only panel replays were recorded. Price-only weights reproduced despite the filing-source repair, apart from unused normalization buffers. Engineering reproducibility was strong; predictive superiority and structural detection were not.

Code and primary readouts:

- [code/modeling/worldline_models/company_response_v3](../code/modeling/worldline_models/company_response_v3)
- [code/modeling/worldline_models/company_response_v3_1](../code/modeling/worldline_models/company_response_v3_1)
- [docs/experiments/E12.md](../docs/experiments/E12.md)
- [experiments/results/E12](../experiments/results/E12)

<a id="e13"></a>
## E13 — November 14 conservative exposure-persistence test

**Recorded status:** completed gate failed. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**No neural training.** Compare old 252-session exposures, rolling/discounted controls, and conservative moves toward recent estimates. Risk was held identical so a “response” improvement could not be purchased by changing forecast scale. Two disjoint future 30-session windows tested persistence.

Selection chose a **25% correction** toward recent exposure. Gains versus the older estimate were **0.72% and 0.38%** across the two windows. Against the stronger updated control, gains were **0.26% and 0.99%**, with the first uncertain. The declared gate required at least **1% in both** and failed.

A continuous-monitoring simulation detected **36.3%** of planted changes within 90 sessions, below the **70%** criterion. Flagged financial cases showed larger gains over a stale comparator but did not consistently beat the stronger control and had little independent calendar support. Alert frequency on real stocks was not mislabeled a false-positive rate because real change labels were absent.

The first bootstrap accidentally dropped short calendar segments; the corrected uncertainty output preserved coefficients, model selection and scores. The original output remained archived. Nineteen tests and independent score/state/monitor replays passed.

**Lesson:** conservative updating was a plausible small lead. Similar differences in two future estimates can arise because both subtract the same noisy old estimate; this shared-anchor artifact must be controlled.

Code and primary readouts:

- [code/research/response_persistence](../code/research/response_persistence)
- [docs/experiments/E13.md](../docs/experiments/E13.md)
- [experiments/results/E13](../experiments/results/E13)

<a id="e14"></a>
## E14 — November 14 information-expansion preparation

**Recorded status:** completed source information probe. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Question:** were we starving the learner of useful company information?

Construct nested **C** (core) and **R** (richer) source views, adding qualified activity/liquidity proxies and operating-cash-flow/capex facts while preserving clocks, issuer roles and masks. Broad development and the historical 32-name population remained separate. Hundreds of source files were audited; dollar-volume units were admitted only where their overlap checks passed.

Simple ridge/tree opportunity tests showed useful added information for **future activity** and, less consistently, **risk**, with little evidence for conditional return improvements. Representative activity gains were ridge **2.86%** and tree **4.86%**; risk ridge **2.48%**, tree about **1.14% uncertain**. Return/response gains were negligible. These controls justified a focused richer-input neural test.

Synthetic omitted-driver tests were also important. A market-only model could flag **58.2%** of stable companies when market–sector correlation changed. Adding the observed sector reduced this to about **6.25%**, and an environment interaction to **5.08%**. In another nonlinear environment, a linear two-factor model false-alerted about **85.9%**, versus **5.47%** with the relevant interaction. A genuine omitted-sector response change could be nearly invisible without that driver.

**Lesson:** some failures were information/model-specification failures, not evidence that the world was stable or that a larger latent would fix it. This preparation stage was mainly statistical/source work; timing-only updates were discarded, not counted as trained financial models.

Code and primary readouts:

- [code/research/information_expansion](../code/research/information_expansion)
- [docs/experiments/E14.md](../docs/experiments/E14.md)
- [experiments/results/E14](../experiments/results/E14)

<a id="e15"></a>
## E15 — November 14 broad behavior-completion campaign

**Recorded status:** completed matched campaign. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Scale:** **30 parents**, SUP/JEPA/FIXED × C/R × five seeds. Each parent ran **42,618 updates over three full passes**, totaling **1,278,540 parent updates**. This was a substantial broad-data campaign, not a tiny 2,000-update pilot. The model had about **109,840 parameters**, 126-session history and 64D state. All eligible remainder batches were retained with proper date weights.

**Positive information result:** SUP-R improved future-activity MSE over SUP-C by **12.409%**, paired seed/calendar interval approximately **[7.07%, 17.25%]**. The benefit survived a matched head replacement, about **13.105%** with a positive interval. This is one of the strongest measured findings in the project: richer qualified observations can help an observable task.

**JEPA risk lead:** JEPA-R improved average future-risk error over SUP-R by about **2.857%** before and **2.656%** after head replacement. However, the seed-aware uncertainty included zero: approximately **[−1.78%, 7.56%]** and **[−1.29%, 6.89%]**. A calendar-only interval conditional on fitted seeds looked more favorable; that narrower uncertainty must not replace the seed-aware result. A tree baseline's absolute risk error remained lower than JEPA-R's in the cited comparison.

Small return and response gains disappeared with repaired heads. Activity persistence was also a strong comparator. The selected practical neural artifact was **SUP-R**, chosen on validation, not a JEPA model selected for the title.

M6 sensitivity remained low and omitted-driver/correlation false alerts remained substantial. Some repaired heads raised sensitivity but also increased false alerts. No identity-migration claim qualified.

Four of 30 learning curves were still improving at their final boundary; this limits claims of universal optimization convergence, but does not turn the existing uncertain gain into a win. The recorded two-worker CPU wall time was around 1.25 hours for the parent campaign, with roughly 2.44 summed worker hours.

Code and primary readouts:

- [code/research/behavior_completion](../code/research/behavior_completion)
- [docs/experiments/E15.md](../docs/experiments/E15.md)
- [experiments/results/E15](../experiments/results/E15)

<a id="e16"></a>
## E16 — November 15 response-function target design

**Recorded status:** design and identifiability. Historical recorded results; numerical campaigns not rerun during repository maintenance.

The next idea was to estimate **a conditional function**, rather than a raw future packet whose distribution changes with the environment. Compare companies under common market queries and account for estimation uncertainty/support.

Cheap analytical and simulated tests first rejected simplistic versions:

- Importance/density-ratio correction on short future packets could be extremely unstable; effective sample size could collapse to around four observations.
- A stable nonlinear function `f(F) = F + 0.3 F³` has different best linear slopes under different driver variances: one example moved from **1.9 to 4.6** without any mechanism change.
- Common-query nonlinear estimation reduced nuisance false alarms in well-supported synthetic settings, particularly at 126 observations. At 20 observations, power was far weaker.
- A fifth-order component can be orthogonal to a finite low-order query bank and remain invisible.
- Two independent teacher targets with loss `(z−t1)·(z−t2)` have the same student gradient as regression to their average, up to a target-only term. Naming that a new objective does not create a new optimization principle.

**Research proposal:** learn a function basis, estimate future response coefficients from completed support observations, predict that target from prior history, and evaluate held-out observable queries. Each ingredient has prior art; novelty would require the full computation to solve an important failure better than strong controls.

Code and primary readouts:

- [docs/experiments/E16.md](../docs/experiments/E16.md)
- [experiments/results/E16](../experiments/results/E16)

<a id="e17"></a>
## E17 — November 15 response-function teacher qualification, v1/v2

**Recorded status:** completed teacher gate failed. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Teacher, not historical student:** four shared coders, basis size 8/16 × two seeds. Each trajectory used **3,000 synthetic + 1,000 financial updates**. Thus **16,000 updates per version**, not 16,000 per coder. Repeating the numerical correction gave **32,000 candidate updates across both versions**.

**Data:** 6,936 legal financial packets at 20/60/126 sessions; coder fit 2010–2014, selection 2015–2016, audit 2017–2018, with separate pooled-prior issuers. A 162-cell synthetic grid contained 10,368 episodes, many coupled across environmental variants rather than independent mechanisms.

**Numerical defect:** float32 solves at condition numbers near 40 million disagreed with a high-precision calculation by up to about **0.19536** in a checked case. The corrected v2 repeated the same design in float64; independent discrepancies fell to **1.94e−9**. MPS could not supply the required precision; CPU was fast. This was not a GPU/capacity bottleneck.

**Capacity did help point estimation:** basis 16 reduced synthetic function MSE from **0.276931 to 0.196338**, a **29.10%** improvement. Kernel control **0.179756** remained stronger. Real disjoint-query error was **7.529412**, versus pooled **8.172373** and quadratic **7.554572**: **7.87%** better than pooled, only **0.33%** better than quadratic with uncertainty spanning zero.

**Reliability failed:** nominal 80% mean-function bands covered **65.6%** before financial adaptation and **50.7%** afterward, below the 70% pilot screen. The adapted larger teacher flagged **25%** of unchanged synthetic functions under a driver-correlation shift, versus **5.5%** before adaptation. Rank-proxy failures were retained but were not the sole reason to reject qualification.

Frozen exchanges implicated both shrinkage and basis adaptation: lowering regularization reduced alerts, and restoring the synthetic basis reduced them further. Coverage remained inadequate. These were post-hoc diagnoses, not qualified repairs.

**Scope:** a teacher seeing completed support observations and realized drivers is a conditional estimator, not an issued forecast. Its normalized return/activity coordinates must be restored to common observable units before comparing periods for change.

Code and primary readouts:

- [code/research/response_function](../code/research/response_function)
- [code/research/response_function_v2](../code/research/response_function_v2)
- [docs/experiments/E17.md](../docs/experiments/E17.md)
- [experiments/results/E17](../experiments/results/E17)

<a id="e18"></a>
## E18 — November 15 geometry/bias repair and adaptation rehearsal

**Recorded status:** completed reliability repairs. Historical recorded results; numerical campaigns not rerun during repository maintenance.

The old identity penalty depended on the scale/rotation of learned basis coordinates. The repair defined a function-space metric on a common query bank, whitened the basis and solved in float64 with checked linear algebra. **All 288 coordinate-invariance checks passed**. That was a real mathematical/implementation improvement.

The bias correction reduced shrinkage bias but increased variance. If `C = λ(Ψ'WΨ + λI)⁻¹`, a correction of the form `Γ+ = Γ + C(Γ−Γ0)` reduces first-order shrinkage bias toward a higher-order remainder; it does not remove sampling noise or model bias for free.

Stage A checked **84 estimator configurations on frozen states**. Stage B completed **12,000 teacher updates** across ordinary adaptation, frozen basis, cross-environment rehearsal and extra-financial-training controls, using paired batches/settings to isolate adaptation.

Rehearsal's financial query-error improvement over ordinary adaptation was only **0.32%**, interval roughly **[−2.13%, 3.24%]**. Wide intervals could improve coverage while becoming too weak to distinguish changes. No neural teacher passed the combined reliability gates. A bias-corrected quadratic control passed one grid but narrowly missed another, so it was not promoted as qualified.

**Lesson:** coordinate invariance was necessary, not sufficient. Better point estimates, calibrated uncertainty, useful power and stable nuisance behavior are separate requirements. This did not support another indefinite teacher-repair loop.

Code and primary readouts:

- [code/research/response_function_v3](../code/research/response_function_v3)
- [docs/experiments/E18.md](../docs/experiments/E18.md)

<a id="e19"></a>
## E19 — November 15 direct student-usefulness comparison

**Recorded status:** completed material gate failed. Historical recorded results; numerical campaigns not rerun during repository maintenance.

Student usefulness was tested directly, separately from whether the teacher could validate M6. Teacher uncertainty was **not** used to weight student losses.

**Arms:** direct observed-outcome learning; fixed quadratic function target; frozen learned-function target; old 20-session packet EMA objective. All shared the historical encoder, observed-outcome losses and matched fitting. The 60-session function target required common **60-session maturity/purge rules for every arm**.

The function targets used **40 support observations within each 60-session future packet**, eight feature-response coordinates and **32 fixed queries**. The learned target was the already selected and frozen coder **REHEARSAL_151152**, with ridge lambda 10, selected on 2015–2016 observed validation error. Its parameters did not update with the student. Thus this branch specifically tested a frozen learned-function auxiliary; it did not test a jointly adapting online function coder. The packet-EMA arm was a distinct control on the same matured population.

**Scale:** 94,123 training examples, four arms × three seeds = **12 students**. Validation extended all from three to four passes and then stopped them. There were **152,160 student updates**, plus matched replacement-head work and a common validation-only head extension. Teacher/student gradients and exact resume were checked.

**Corrected later results:**

| Contrast | Estimated gain relative to direct | Interpretation |
|---|---:|---|
| Learned function target, original heads | **−0.44%** | Worse, no demonstrated benefit |
| Learned function target, extended matched heads | **+0.27%**, interval about **[−0.15%, +0.80%]** | Uncertain, below 1% gate |
| Fixed quadratic target, matched heads | **+0.34%**, about **[+0.15%, +0.53%]** | Small representation effect, below declared practical gate |

**What that score measures:** the primary conditional MSE averages four observed coordinates—signed response, second moment, downside moment and activity—over dates and three seeds. It is not just the error of a conditional-return mean or a distance to teacher embeddings. The direct learner's original-head score was **0.742642**, versus **0.825434** for the zero/EWMA conditional reference and **0.833147** for a historical quadratic function. This positive information result matters: a useful company-response learner existed even though the learned-function auxiliary failed to improve it. It is not clean evidence of neural or JEPA superiority because the direct model received richer legal histories/company inputs than the historical driver/outcome regression.

The MNST repair occurred during this evaluation; the original and corrected scores were both retained. The updated numbers above use corrected labels. Training/selection and marginal forecasts were unaffected.

**Conclusion:** the frozen learned-function-target branch did not earn a continuation on its measured merits. The small fixed-target effect was preserved, not rounded into zero or inflated into a breakthrough. This is evidence about a specific frozen target and task, not a theorem against every function-based JEPA.

Code and primary readouts:

- [code/research/response_student](../code/research/response_student)
- [docs/experiments/E19.md](../docs/experiments/E19.md)

<a id="e20"></a>
## E20 — November 16 pretraining/transfer to reported cash generation

**Recorded status:** completed transfer no jepa benefit. Historical recorded results; numerical campaigns not rerun during repository maintenance.

**Question:** perhaps JEPA needs genuine pretraining and transfer to a different observed company outcome, rather than another auxiliary loss on the same forecast task.

Four starts were compared: random initialization, supervised pretraining, masked reconstruction, and temporal JEPA with **a shared encoder and gradients through both views, not an EMA teacher**. Future views were 20/60/120 sessions. The supervised control received all eligible pretraining labels. Future filing inputs were not symmetrically present in the JEPA target, so this did not test every possible multimodal JEPA formulation.

**Outcome:** next reported `(operating cash flow − capex) / assets`. Some target quarters were partly elapsed when forecasting; it is a report/nowcast-style business outcome, not an identity label.

**Support:** 44,259 pretraining histories; a separate 16,590-case issuer-validation set; 1,541 downstream training cases; 2,146 later fit-issuer cases plus 790 held-out-issuer cases. The later primary sample spanned only about 14 report quarters. Encoder about 356,480 parameters, predictor about 375,682.

**Training:** nine pretraining fits and 36 downstream fits = **45 neural fits**, **92,384 parent updates**, three paired seeds, 25/50/100% label settings. All pretraining arms received the same eight passes; downstream fits used the matched finite schedule.

**Results:** full-label JEPA MAE was **1.31854 percentage points of assets**, versus **1.28990** from scratch: **2.22% worse**, with uncertainty spanning zero. Frozen JEPA states were **9.55% worse** than frozen random features; fine-tuned held-out-issuer error was **6.52% worse**. A small 50%-label gain did not persist at 25% or full labels. Representations remained varied; this was not a collapsed-state explanation. A later-lowest tree score did not replace the validation-selected raw ridge control.

**The common accounting bypass is essential context.** Every downstream method also received a strong **past-only 19-field ledger**, including up to four OCF/capex pairs, availability, ages and a seasonal reference. RANDOM_frozen therefore means a trained ridge readout on a frozen random encoder **plus this ledger**, not random forecasts; RANDOM_fine means random initialization followed by supervised downstream training. The three JEPA deficit comparisons above all have uncertainty intervals spanning zero. Frozen supervised and reconstruction starts had approximately **1.12% and 1.63% lower point MAE** than frozen random features, respectively, without establishing confirmed gains. Those modest non-JEPA pretraining findings should not disappear into a blanket claim that all pretraining failed.

**The transferred information was specifically market-oriented.** Future-view construction masked all future filing values and metadata, including newly published filings and carried-forward facts. Checkpoint selection used the first 20 market outcomes and excluded ten business outcomes. SUP already received eligible accounting labels during pretraining, while the JEPA branch did not predict a future accounting view. The pretraining predictor was discarded for the common downstream readout. These are declared task/selector boundaries and possible diagnostic questions, not proven causes of failure or validated remedies. A frozen-ridge versus full-fine-tuning comparison also changes the head and optimization; it does not isolate encoder forgetting.

**Verification nuance:** 72 checkpoint/input replays were recorded, but these covered only two distinct issuer/date inputs across 36 procedures. Do not describe them as 72 independent financial cases. Independent arithmetic, filing reconstruction, score reductions and archive preservation passed.

**Conclusion:** this pretraining recipe did not establish useful cash-generation transfer. It also showed that the project had tested more than an EMA teacher attached to a tiny GRU.

---

Code and primary readouts:

- [code/research/company_transfer](../code/research/company_transfer)
- [docs/experiments/E20.md](../docs/experiments/E20.md)
- [experiments/results/E20](../experiments/results/E20)

<a id="e21"></a>
## E21 — November 16–17 final architecture comparison

**Recorded status:** completed matched objective comparison. Historical recorded results; numerical campaigns not rerun during repository maintenance.

This campaign compared data views, training objectives, sequence backbones, output heads and calibration under a coordinated evaluation.

**Data:** a new admitted source view, MNST repair carried forward, unsupported special-claim transitions masked, known-close clock, fit-only normalization. **531,853 eligible fit examples from 278 fit issuers over 2010–2018**. The 503-security/500-issuer archive remained the enclosing universe. Horizon-specific support was preserved, with approximately 531,853 / 530,737 / 526,552 valid 1/5/20-session labels. Issuer roles and the 2021 gap remained explicit.

**Core alternatives:**

- SUP: observed-outcome losses only.
- FIXED: the same model plus a fixed future-summary target.
- PRIOR_JEPA: financial-prior anchor plus latent revision objective, informed by STOCK-JEPA prior art.
- MARKET_JEPA: the same retained predictor with a future-market-conditioned latent objective, informed by MC-JEPA prior art.
- R versus richer X information views.
- Attention, GRU and TCN backbone controls under the declared common task/budget.
- Statistical/tree references, PCA/ridge, factor controls and implemented IPCA-style comparison where admitted.
- Matched frozen-state readout replacement to separate representation from head behavior.

**Actual scope:** **27 neural parent trajectories**, **30 frozen readout fits**, additional conventional controls and scorecards. The main fit budget was 12 passes with a frozen finite extension policy, not a single quick pilot. Free Kaggle GPU work was genuinely used for selected GRU/TCN and matched-objective jobs and imported with verification; much of the campaign ran locally. Earlier cloud-probe notes saying “no cloud run yet” are historically true but superseded.

The final research choice was **MARKET_JEPA / R / attention / seed 161165**. The practical reference was **PCA_RIDGE_2**, rank **32**, ridge penalty **1.0**, selected under the prespecified **0.5% practical tie rule**. Its validation score **0.964765** was within that band of the minimum **0.962104**. This is a selection-policy choice, not evidence that the tied penalties differ meaningfully.

**Learning-curve evidence matters:** 26 of 27 parents selected pass 1 for the response criterion. The selected model's observable training loss improved from approximately **−1.7700 to −2.4721** over 12 passes, while its validation response-state score worsened from **0.8281 to 1.3879**. This argues against simply extending this recipe's optimization. It does not prove every larger architecture or different information source would fail.

**Five-seed matched evidence:**

| JEPA comparison | Representative relative result | Claim status |
|---|---:|---|
| Native forecast score versus SUP | **−0.736%** gain | JEPA worse |
| Native response-state composite versus SUP | **−1.395%** | Worse; this composite is not pure conditional-mean error |
| Forecast after matched nonlinear head | **+0.229%** | Adjusted interval spans zero |
| Response composite after matched nonlinear head | About **−0.940%** | No benefit |
| Future-risk/activity contrasts | Small/mixed | No declared JEPA gate passed |

The response-state composite is **50% conditional-response error + 25% future-return-risk error + 25% activity error**. Calling its result “conditional response improvement” without that definition is misleading. “Future risk” here is future log-return RMS, not factor-residual RMS.

Eight contrasted hypotheses used adjusted uncertainty (99.375% intervals in the declared family) and a practical improvement criterion around 1%. Ordinary 95% intervals were retained descriptively. Removing the correction or lowering the threshold after seeing results would not establish the originally claimed win.

**Decision:** preserve MARKET_JEPA as the project's explicit research model, PCA/ridge as its practical reference, and finish the system. No task met the declared JEPA-specific improvement criterion. That decision did not erase the earlier small positive findings or claim JEPA was universally impossible.

Code and primary readouts:

- [code/research/worldline_final](../code/research/worldline_final)
- [code/research/worldline_cloud](../code/research/worldline_cloud)
- [code/research/worldline_acceleration](../code/research/worldline_acceleration)
- [docs/experiments/E21.md](../docs/experiments/E21.md)
- [experiments/results/E21](../experiments/results/E21)

<a id="e22"></a>
## E22 — November 17 annual and serving model builds

**Recorded status:** completed annual serving builds. Historical recorded results; numerical campaigns not rerun during repository maintenance.

The final build performed **four one-pass JEPA refits and four PCA/ridge refits**:

| Model fold | Eligible neural fit examples | Purpose |
|---|---:|---|
| Annual 2024 | 708,247 | Frozen retrospective annual forecast evaluation |
| Annual 2025 | 779,716 | Same |
| Annual 2026 | 851,848 | Partial-year evaluation on available qualified history |
| Serving | 1,551,618, across 497 fit issuers | Current supported-company inference, not an independent issuer-holdout model |

Annual parameters/transforms stop at the preceding June; the following July–December calibration targets mature before the evaluation year. Held-out/protected issuer roles remain out of annual fitting and calibration. The serving fit deliberately expands the population and is not used to rewrite independent annual results.

The serving parameter cutoff is **20 April 2026**. It ran **6,062 retained optimizer updates**, one selected pass. Its **126 calibration origins** span **21 April–19 October**, with labels mature by **16 November**. Four disposable gradient-calibration prefixes were accounted separately; they are not extra retained models.

Measured MPS annual fitting took roughly four to five minutes per one-pass model. The full data were local; no A100 was needed. A source refresh extended eligible market data to 16 November, while qualified SEC facts retained their August vintage and age limits.

All eight saved models replayed. Standalone CLI/API, history/cutoff checks, calibration availability, Predict-One/Predict-All agreement and conditional-query rejection were verified. The original final package sealed **4,882 files**. These are archived files, not 4,882 independently trained models.

Code and primary readouts:

- [code/research/worldline_final_build](../code/research/worldline_final_build)
- [docs/experiments/E22.md](../docs/experiments/E22.md)

<a id="e23"></a>
## E23 — November 17 independent delivery review and frozen-weight corrections

**Recorded status:** completed corrected delivery monitor unqualified. Historical recorded results; numerical campaigns not rerun during repository maintenance.

The independent review found three useful issues without new neural training:

1. **M6 score/estimand mismatch:** a mean of local effect confidences could never cross the chosen threshold for certain pure slope changes, even with exact coefficients. It needed a score for the declared global function difference.
2. **Forecast location weakness:** replacing the JEPA mixture mean with a PCA mean while preserving component offsets/scales helped retrospectively. That localized an output weakness without proving the representation was useful.
3. **VIX3M source rejection:** valid primary Cboe observations were recoverable despite a failed Yahoo comparison route.

A bounded correction pass repaired the M6 statistic, repeated its fixed suite, restored primary VIX3M values in a new source version, and fitted an explicit past-only mean/scale correction around frozen JEPA/PCA weights. It did **not** retrain the encoder, erase old results or launch another architecture tournament.

The corrected delivery is the current completed research release. Its architecture, results and M6 limitations are detailed next.

---

Code and primary readouts:

- [code/research/worldline_final_corrections](../code/research/worldline_final_corrections)
- [docs/experiments/E23.md](../docs/experiments/E23.md)
- [experiments/results/E23](../experiments/results/E23)

<a id="e24"></a>
## E24 — November 30 fixed-marginal portfolio dependence

**Recorded status:** completed dependence gate failed. Completed retrospective study in saved readout; no rerun during maintenance.

# Fixed-marginal portfolio-dependence experiment

**Completed: 30 November 2026.**

This experiment tests selection of training portfolios from earlier reference-model forecast errors. It does not test a new JEPA encoder or alter the deployed forecasting model.

**Decision: No material dependence improvement under the declared gates.**

| Portable audit comparison | Gain and paired 95% interval |
| --- | --- |
| Hedge spreads versus selected classical (historical) | +0.092% [-0.003, +0.185] |
| Hedge spreads versus identical ordinary-query network | +0.019% [+0.007, +0.038] |
| Baskets versus selected classical | +0.101% [-0.387, +0.754] |
| Baskets versus identical ordinary-query network | -0.003% [-0.053, +0.036] |

Positive gain means smaller normalized left-tail CRPS. Intervals use 5,000 paired 63-session moving-block replicates with paired seeds resampled together. The number of portfolios and seeds does not multiply market-day support.

## Locked spending gates

| Gate | Result |
| --- | --- |
| classical gain at least 1pct | FAIL |
| classical 63 ci lower positive | FAIL |
| ordinary gain positive | PASS |

Historical replication proceeds only if every gate passes. A basket, context, favorable-seed or hindsight-oracle result cannot substitute for the portable hedge endpoint.

Code and primary readouts:

- [code/research/portfolio_dependence](../code/research/portfolio_dependence)
- [docs/experiments/E24.md](../docs/experiments/E24.md)
- [experiments/results/E24](../experiments/results/E24)

<a id="e25"></a>
## E25 — Forecast mean and uncertainty attribution

**Recorded status:** completed frozen attribution. Completed retrospective study in saved readout; no rerun during maintenance.

# Frozen JEPA forecast attribution study

Completed 30 November 2026. This retrospective study evaluates saved forecasts while holding the trained neural weights fixed.

## Main findings

The prespecified common-mean uncertainty test does **not establish a material JEPA objective advantage**. JEPA's relative gains are -0.283% against SUP and -0.631% against FIXED. Both adjusted intervals include zero, and their upper bounds are below the prespecified 1% material-gain threshold. This applies to these frozen models and this retrospective population; it is not an impossibility statement about JEPA.

The annual diagnosis is more precise than the original correction-package claim. The published 3.02% gain reproduces. In the source-first additive bridge, holding the original calibrated component scales fixed while moving the mean contributes **+3.123 percentage points** of the original score. Source plus original-center calibration contributes -0.010 points, and the subsequent component-scale refit contributes -0.093 points. Those three terms sum to the 3.02% endpoint improvement. NLL-based scale fitting does not necessarily improve out-of-sample CRPS.

The selected delayed interval adaptation raises coverage from 74.36% to 78.16% versus the static past-adjusted control, but increases width and makes proper interval score worse by 0.84%. It fails the prespecified helpfulness rule. Coverage improvement alone is insufficient.

## Data and estimands

Forecast issue time is 18:00 America/New_York after the completed exchange session. Outcomes are comparable-capital **log returns** over 1, 5 and 20 subsequent archived exchange sessions. The common center is the archived PCA-ridge **mean log return** for that stock/date/horizon. Expected simple capital return is not held fixed by this construction; the proper scores here are evaluated in log-return units.

E21 supplies SUP, FIXED and MARKET_JEPA at five matched training seeds, 161161–161165, and the validation-selected PCA_RIDGE_2 reference. Calibration uses matured 2020 fit and issuer_validation outcomes. Scoring uses fit issuers in the later 2023–partial-2026 development period. Eligible dates are 915, 911 and 896 at the three horizons. Seeds are paired and **scores are averaged**, not forecast distributions. All 15 parents use the same archived role and horizon masks.

The annual study supplies a single frozen neural seed, 161165, refitted separately before each 2024, 2025 and partial-2026 fold. It uses each fold's prior July–December matured calibration and scores issuer_holdout. Pooled eligible dates are 663, 651 and 606. Its calendar uncertainty is separate from E21's paired seed/calendar uncertainty. The periods overlap and are not independent replications. The source is modern-vintage and the universe is survivor-selected; neither study is a pristine prospective test. The exclusion of numeric 2021 observations and all gap/maturity masks is retained.

For CRPS, issuer scores are averaged within each valid issue date, divided by the fold's fit-derived horizon reference, averaged over dates within each horizon, then equally averaged over the three horizons. Annual dates are pooled before horizon averaging. NLL, MAEs, widths and interval scores retain their stated log-return units.

## Reproduction gate

| Archived annual variant | Recomputed pooled normalized CRPS |
| --- | ---: |
| Original JEPA, already scale calibrated | 1.193761671 |
| Combined hybrid | 1.157714425 |
| Qualified-source PCA | 1.160813074 |

The historical E21 raw gains reproduce as -0.736% against SUP and 0.088% against FIXED. All raw and native-calibrated E21 seed scores were checked against their archived scorecards. The worst absolute replay error across the gates was 2.06e-10. Historical E21 clipping and float32 casts are retained for that reproduction. New geometric transformations use float64 and normalize only weight-sum error no larger than 5e-7.

Code and primary readouts:

- [code/research/jepa_forecast_attribution](../code/research/jepa_forecast_attribution)
- [docs/experiments/E25.md](../docs/experiments/E25.md)
- [experiments/results/E25](../experiments/results/E25)
