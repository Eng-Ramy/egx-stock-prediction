# Egyptian Exchange Closing-Price Prediction

Research documentation for machine-learning closing-price prediction, an exploratory bidirectional LSTM experiment, and rule-based decision support for selected Egyptian Exchange stocks.

**Authors:** Ramy S. Ebeid, Mona M. Nasr, and Laila El Fangrey.

**Working manuscript title:** *Machine Learning and Deep Learning Framework for Closing-Price Prediction, Direction Inference, and Rule-Based Recommendation in the Egyptian Exchange*. The final title should match the submitted manuscript.

> **Preparation status:** This README describes the experiments reported in the manuscript. The original code, data files, software environment, and execution entry points have not yet been checked against this documentation. The folder layout below is proposed. Fields marked `TO_COMPLETE` must be completed from the actual research files before this repository is presented as a complete reproducibility package. Numerical results below are manuscript-reported values; they have not been recomputed during preparation of this README.

## 1. Overview

The study evaluates five regression models for predicting a single closing price five trading days ahead. Training observations come from four Egyptian Exchange stocks, and evaluation uses a fifth stock, HRHO.CA, over overlapping calendar periods. This evaluates transfer to a held-out stock within the sampled period.

The framework converts the five-day price forecast into an implied return, a direction label, and a Buy, Hold, or Sell label using fixed thresholds. The manuscript also describes a Streamlit interface for presenting historical data and model outputs.

A separate exploratory bidirectional long short-term memory (BiLSTM) experiment uses historical COMI.CA closing-price sequences to predict the next trading-day close. Its inputs, prediction horizon, and evaluation design differ from those of the regression experiment.

## 2. Data

### Source and coverage

- **Source reported in the manuscript:** Yahoo Finance, accessed through the `yfinance` Python library.
- **Observed date range:** 9 May 2021 to 6 May 2026, inclusive of the first and last observations reported in the manuscript. These dates are not the retrieval date or a specification of the download API arguments.
- **Frequency:** Daily trading observations.
- **Reported market-data records:** 6,050 total; 1,210 per stock.
- **Reported engineered samples:** 5,780 total; 1,156 per stock.
- **Raw fields:** `Date`, `Symbol`, `Open`, `High`, `Low`, `Close`, and `Volume`.

| Symbol | Company | Role in the reported experiments |
| --- | --- | --- |
| `COMI.CA` | Commercial International Bank | ML training; separate BiLSTM experiment |
| `EAST.CA` | Eastern Company | ML training |
| `ETEL.CA` | Telecom Egypt | ML training |
| `FWRY.CA` | Fawry for Banking Technology and Electronic Payments | ML training |
| `HRHO.CA` | EFG Holding | ML cross-stock holdout |

### Data access and provenance

| Item | Information to complete |
| --- | --- |
| Permitted access route for the original data snapshot | `TO_COMPLETE_RAW_DATA_ACCESS` |
| Access to processed data, split indices, and figure source data | `TO_COMPLETE_DERIVED_DATA_ACCESS` |
| Retrieval date, `yfinance` version, and download arguments | `TO_COMPLETE_DOWNLOAD_PROVENANCE` |
| Price-adjustment and corporate-action settings | `TO_COMPLETE_PRICE_SETTINGS` |
| Conditions for access, redistribution, and reuse | `TO_COMPLETE_DATA_TERMS` |

Public redistribution of third-party market data must follow the applicable provider terms. The software license for `yfinance` does not itself establish permission to redistribute downloaded data; consult the [project's data-use guidance and linked provider terms](https://github.com/ranaroussi/yfinance#legal-stuff). Document any restrictions and the actual route by which readers can obtain the required data.

The exact original data snapshot is needed to verify the reported experiments. A new download should be identified separately, with its retrieval date and settings, and compared with the original snapshot before it is used for replication.

## 3. Experimental design

| Aspect | Machine-learning experiment | Exploratory BiLSTM experiment |
| --- | --- | --- |
| Prediction target | One closing price at `t + 5` trading days | Next trading-day closing price |
| Inputs | 17 numerical predictors | 60 preceding COMI.CA closing prices |
| Models | Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost | Bidirectional LSTM |
| Training observations | 4,624 engineered rows from COMI.CA, EAST.CA, ETEL.CA, and FWRY.CA | 919 sequences |
| Held-out observations | 1,156 HRHO.CA rows | 230 sequences reused for validation and testing |
| Scaling reported | `StandardScaler` fitted on the four-stock training subset within scikit-learn pipelines | Min–Max scaling fitted on the complete COMI.CA series before splitting |
| Interpretation | Cross-stock evaluation over overlapping dates | Exploratory model-development evidence |

### Machine-learning predictors and settings

The 17 predictors reported in the manuscript are:

1. Open, High, Low, Close, and Volume: five variables.
2. Simple moving averages over 14 and 50 trading observations: two variables.
3. Exponential moving average over 14 observations: one variable.
4. Relative Strength Index over 14 observations: one variable.
5. Moving Average Convergence Divergence: one variable.
6. Upper and lower Bollinger Bands: two variables.
7. Average True Range: one variable.
8. On-Balance Volume: one variable.
9. Logarithmic return: one variable.
10. Rolling mean and rolling standard deviation over 10 observations: two variables.

The four ensemble models were reported as using 100 estimators and random state 42. Other parameters were described as defaults. Exact library versions, parameter names, and indicator settings must be recorded from the original implementation; unspecified settings should not be replaced with assumed defaults.

### BiLSTM configuration

The manuscript reports two bidirectional recurrent layers, each with 50 LSTM units per direction and followed by dropout of 0.20, a dense layer with 25 units, and one linear output. Training used Adam with mean squared error, a maximum of 100 epochs, batch size 32, and early-stopping patience of 10.

The reported 919 training and 230 held-out sequences total 1,149. A conventional one-step construction from 1,210 observations with a 60-observation window would yield 1,150 sequences before additional exclusions. The original sequence indices and loop boundaries must be checked to explain this difference; the reported counts are retained here.

## 4. Results reported in the manuscript

The following scores concern the five-day HRHO.CA cross-stock holdout. They are transcribed from the manuscript and are not new execution results.

| Model | RMSE | MAE | MAPE (%) | R² |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 1.0669 | 0.7583 | 4.3241 | 0.9749 |
| LightGBM | 1.1565 | 0.8298 | 4.7191 | 0.9705 |
| Random Forest | 1.2298 | 0.8963 | 5.1588 | 0.9667 |
| XGBoost | 1.2590 | 0.9240 | 5.2451 | 0.9650 |
| CatBoost | 1.4819 | 1.0984 | 6.1333 | 0.9516 |

RMSE and MAE use the units of the supplied closing-price series. MAPE is expressed as a percentage. These results describe the specified cross-stock split; they do not establish performance on a later, untouched calendar period.

For the separate BiLSTM experiment, the minimum monitored validation MSE was **0.002403 at epoch 5**, and training ended at epoch 15. This is a loss on the scaled series, not an independently evaluated test error in original price units. It should not be ranked against the regression scores above.

## 5. Direction and rule-based outputs

For the machine-learning forecast, the implied percentage return is:

`predicted_return_pct = 100 × (predicted_close_t_plus_5 − close_t) / close_t`

| Output | Rule |
| --- | --- |
| Buy | Predicted return greater than `+2%` |
| Hold | Predicted return from `−2%` to `+2%`, including both boundaries |
| Sell | Predicted return less than `−2%` |

The direction label follows the sign of the same predicted price change. No separate direction classifier was trained.

The manuscript also describes a heuristic variability percentage calculated as the 10-observation rolling standard deviation divided by the current closing price, multiplied by 100. Its displayed categories are Low at values up to 2%, Medium above 2% and up to 5%, and High above 5%. These categories have not been calibrated as probabilities of investment loss.

Directional accuracy, recommendation accuracy, and trading profitability after transaction costs were not evaluated in the reported experiments. The labels are research outputs, and their interpretation is limited to the documented rules and evaluation scope.

## 6. Proposed repository organization

The paths below describe the intended organization. Confirm or update them to match the files actually uploaded; this table does not assert that these files are already included.

| Path | Intended content |
| --- | --- |
| `README.md` | Study overview, data access, execution instructions, and evaluation scope |
| `notebooks/` | Original research notebooks, if used |
| `src/` | Data preparation, feature generation, training, and evaluation scripts |
| `data/raw/` | Original data snapshot, where redistribution is permitted |
| `data/processed/` | Engineered features and targets, where sharing is permitted |
| `data/splits/` | Stock/date identifiers and sequence indices for the actual splits |
| `data/README.md` | Data dictionary, provenance, download settings, and access conditions |
| `results/` | Saved predictions, metrics, and source values for figures |
| `figures/` | Research figures generated from the documented outputs |
| `requirements.txt` | Dependencies pinned to the original execution environment |
| `LICENSE` | Confirmed software licensing terms |
| `CITATION.cff` | Confirmed authorship, version, and citation metadata |

## 7. Environment and execution

### Environment information

| Item | Value |
| --- | --- |
| Python version | `TO_COMPLETE_PYTHON_VERSION` |
| Dependency versions / original environment | `TO_COMPLETE_ENVIRONMENT` |
| Operating system and relevant CPU/GPU details | `TO_COMPLETE_COMPUTE_ENVIRONMENT` |
| BiLSTM random seed, learning rate, and inference checkpoint | `TO_COMPLETE_BILSTM_EXECUTION_SETTINGS` |

The original software environment must be recorded before execution instructions are treated as verified. In particular, version-dependent default parameters should be resolved against the code used for the manuscript.

### Installation template

After a verified `requirements.txt` has been added, open a terminal in the repository directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

These are environment-setup instructions for the completed repository. They have not been tested with the original research code during preparation of this documentation.

### Execution order

Complete the entry-point column with the actual notebook or script and its required arguments.

| Stage | Expected task | Entry point |
| --- | --- | --- |
| 1 | Obtain the documented data snapshot through the permitted access route | `TO_COMPLETE_DATA_ENTRY_POINT` |
| 2 | Prepare features and targets, verify row counts, and save the exact split identifiers | `TO_COMPLETE_PREPROCESSING_ENTRY_POINT` |
| 3 | Train and evaluate the five regressors on the reported cross-stock split | `TO_COMPLETE_ML_ENTRY_POINT` |
| 4 | Run the separate COMI.CA BiLSTM experiment and save its sequence indices and training history | `TO_COMPLETE_BILSTM_ENTRY_POINT` |
| 5 | Export predictions, recompute metrics, and generate the manuscript figures | `TO_COMPLETE_RESULTS_ENTRY_POINT` |
| 6 | Launch the Streamlit interface, if its implementation is included | `TO_COMPLETE_APP_ENTRY_POINT` |

Compare the resulting metrics with Section 4 and document any differences, including software versions, data changes, random variation, or changes to preprocessing. If a corrected experimental protocol is introduced, preserve the original manuscript release and identify the new experiment separately.

## 8. Evaluation scope and remaining verification

- Training and holdout stocks cover overlapping dates. The regression scores measure the reported cross-stock setup, not prospective forecasting performance.
- The BiLSTM experiment used full-series scaling and reused held-out sequences for validation and testing. Its loss curve is exploratory development evidence.
- The two experimental branches differ in stock coverage, input representation, and prediction horizon. Their reported scores do not form a direct model comparison.
- The manuscript does not report a persistence benchmark, walk-forward evaluation, directional metrics, or a transaction-cost-aware trading backtest.
- Original code is needed to resolve unspecified indicator parameters, data-cleaning effects, the BiLSTM sequence-count difference, and the checkpoint used for inference.
- The Streamlit application entry point, available model inventory, and displayed outputs remain to be verified against the uploaded implementation.

## 9. Release, citation, and licensing

| Item | Value |
| --- | --- |
| GitHub repository | `TO_COMPLETE_REPOSITORY_URL` |
| Manuscript-associated release tag and commit | `TO_COMPLETE_RELEASE_AND_COMMIT` |
| Archived code version DOI, if created | `TO_COMPLETE_CODE_VERSION_DOI` |
| Dataset version / DOI, if separately archived | `TO_COMPLETE_DATA_VERSION_IDENTIFIER` |
| Software license | `TO_COMPLETE_CODE_LICENSE` |

Cite the specific code and data versions associated with the reported experiments. Once the metadata is confirmed, add a `CITATION.cff` file and update the manuscript's Code availability and Data availability statements with the actual access routes.

Software licensing and third-party data-use conditions must be documented separately. No software license or dataset redistribution permission is assigned by this README draft.

## 10. Contact

**Corresponding author:** Ramy S. Ebeid  
**Email:** rami_saeed_1057@fci.capu.edu.eg

For replication questions, include the release tag or commit, software environment, data version, and the notebook or script used.
