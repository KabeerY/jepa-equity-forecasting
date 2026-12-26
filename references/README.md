# Research references

Selected primary literature used in the forecast-attribution study. Experimental settings and data limitations are documented with the [study records](../experiments/README.md).

- Assran, Mahmoud; Duval, Quentin; Misra, Ishan; Bojanowski, Piotr; Vincent, Pascal; Rabbat, Michael; LeCun, Yann; Ballas, Nicolas. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. 2023.
- Bates, J. M.; Granger, C. W. J.. [The Combination of Forecasts](https://doi.org/10.1057/jors.1969.103). 1969.
- Gneiting, Tilmann; Ranjan, Roopesh. [Combining Predictive Distributions](https://doi.org/10.1214/13-EJS823). 2013.
- Thimonier, Hugo; De Melo Costa, Jos\'e Lucas; Popineau, Fabrice; Rimmel, Arpad; Doan, Bich-Li\^en. T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data. 2025.
- Mahns, Simon; Balestriero, Randall; Assran, Mido. [Joint-Embedding Predictive Learning of Latent Market States in U.S. Equities](https://proceedings.mlr.press/v306/mahns26a.html). 2026.
- Luo, Yizhi; Yi, Jiahe; Zhang, Jianhui; Sun, Shuo. STOCK-JEPA: Prior-Anchored Latent Revision Representation Learning in Equity Markets. 2026.
- Wang, Yuqi; Liu, Fengyuan; Li, Mukai; Luo, Haochen; Li, Lei; Liu, Qi. Market-Conditioned JEPA: Learning from Unpredictable Market Shocks. 2026.
- Nie, Yuqi; Nguyen, Nam H.; Sinthong, Phanwadee; Kalagnanam, Jayant. A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers. 2023.
- Gu, Shihao; Kelly, Bryan; Xiu, Dacheng. [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). 2020.
- Gneiting, Tilmann; Raftery, Adrian E.. [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). 2007.
- Gneiting, Tilmann; Balabdaoui, Fadoua; Raftery, Adrian E.. [Probabilistic Forecasts, Calibration and Sharpness](https://doi.org/10.1111/j.1467-9868.2007.00587.x). 2007.
- K\"unsch, Hans R.. [The Jackknife and the Bootstrap for General Stationary Observations](https://doi.org/10.1214/aos/1176347265). 1989.
- U.S. Securities; Exchange Commission. [EDGAR Application Programming Interfaces (APIs)](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). 2024.
- Cboe Global Markets. [VIX3M Index Dashboard](https://www.cboe.com/us/indices/dashboard/vix3m/). .
- Vaswani, Ashish; Shazeer, Noam; Parmar, Niki; Uszkoreit, Jakob; Jones, Llion; Gomez, Aidan N.; Kaiser, Lukasz; Polosukhin, Illia. Attention Is All You Need. 2017.
- Loshchilov, Ilya; Hutter, Frank. Decoupled Weight Decay Regularization. 2019.
- Shapley, Lloyd S.. [A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018). 1953.
- Gibbs, Isaac; Cand\`es, Emmanuel. Adaptive Conformal Inference Under Distribution Shift. 2021.

## Data sources

Company filings use SEC EDGAR facts and filing clocks. Price and market-proxy adapters record their providers and transformations. Separate event studies use the Federal Reserve Bank of San Francisco monetary-policy event-study and surprise datasets. Dated SPY holdings supply a labelled display-weight proxy.

Raw observations and model tensors are separate assets. See the [data guide](../docs/guides/DATA_AND_ARTIFACTS.md) for availability and redistribution boundaries.
