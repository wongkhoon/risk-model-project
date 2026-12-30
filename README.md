# Loan Status Classification with XGBoost

[![Windows CI](https://github.com/wongkhoon/risk-model-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wongkhoon/risk-model-project/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
[![MIT License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Project overview

This project is an independent extension of my original [data science take-home assessment](https://github.com/wongkhoon/DS-Assessment). I turned the notebook analysis into a Python pipeline for training, batch scoring and monitoring changes in model scores. I added a FastAPI endpoint for batch scoring and regression tests to check that the same loan receives the same score alone and in a batch.

The current XGBoost model uses 268 features from loan, underwriting and payment records to classify **recorded loan status**. I grouped the original statuses into two classes.

- **Adverse** includes internal and external collections, returned items, settled bankruptcies and charge-offs, including those later paid off.
- **Non-adverse** includes loans paid off in full or through settlement, new loans, loans pending payoff, voided records and withdrawn applications. A new loan can still default later, so this label does not guarantee repayment.

**Key finding**

The model distinguished the two groups more reliably when it could use later payment records. On the same 474 recent loans, its ranking score (ROC-AUC) fell from **0.8085 to 0.6577** when I excluded payments after 18 March 2017. These results cannot tell us how well the model would predict future default at the time of application.

The [original CatBoost release and flowchart](https://github.com/wongkhoon/risk-model-project/blob/v0.1.0/README.md) remain available for reference.

[Workflow](#workflow) · [Historical results](#historical-results) · [Run the public tests](#run-the-public-tests)

## Workflow

[run_pipeline.py](run_pipeline.py) trains the model, builds a simulated batch, scores eligible loans and checks for drift. FastAPI runs separately and uses the same saved model.

```mermaid
flowchart TD
    A["Prepared data and borrower split"] --> B["Train XGBoost"]
    B --> C["Saved model"]
    B --> D["Holdout scores"]
    B --> E["Training metrics and registries"]
    F["Loan, payment and underwriting CSVs"] --> G["Select recent applications"]
    G --> H["Link records and build loan features"]
    H --> I["Score eligible loans"]
    C --> I
    I --> J["Batch predictions"]
    J --> K["Compare score distributions"]
    D --> K
    K --> L["Monitoring log"]
    M["Model-ready records"] --> N["FastAPI batch scoring"]
    C --> N
    N --> O["JSON predictions"]
```

| Component | What it does |
| --- | --- |
| [Training and registries](src/train.py) | Checks file hashes and borrower separation. Records the dataset, hyperparameters, model and baseline in four registries. Verifies scores after reloading the model. |
| [Batch simulation](src/build_simulated_batch.py) | Selects applications within 30 days of the latest application date and retrieves all linked payments and underwriting records. |
| [Feature engineering](src/feature_engineering.py) | Aggregates payments by loan ID and validates the joins across the three sources. |
| [Batch inference](src/inference_pipeline.py) | Saves engineered features and scored records as Parquet files. |
| [Scoring](src/predict.py) and [FastAPI](app.py) | `POST /predict-batch` accepts a list of records. Each must have exactly the expected feature keys. Individual values can be null, but an all-null record is rejected. The response contains a list of scores under `predictions`. |
| [Monitoring](src/monitoring.py) | Compares the batch score distribution with the holdout baseline using a two-sample Kolmogorov–Smirnov (KS) test. |

[Configuration](src/config.py) defines the output locations, including `models/train_metrics.json`, `simulation/processed_batch/predictions.parquet` and `models/monitoring_log.json`.

### Which applications received scores?

The historical simulation selected **42,471 applications**. Only **4,029 (9.49%)** had matching loan, underwriting and payment records. The batch results describe that subset. Applications without a complete match received no score.

The simulated batch and holdout baseline shared **842 loans across 841 borrowers**. The overlap violates the independence assumption of the KS test, so I use the statistic as a descriptive comparison. A drift flag alone cannot establish a change in model accuracy. Measuring accuracy requires observed outcomes.

### Why payment aggregation matters

The earlier implementation could lose payment summaries for loans with only rejected attempts. I changed the aggregation to start with every distinct, non-null loan ID in the payment data and left-join each summary.

For example, two rejected payments of 100 and 200 must produce **two rejected attempts totalling 300**, even if the loan has no successful payments. The [payment test](tests/test_payment_merge.py) checks those totals. The [scoring tests](tests/test_regression.py) check that this loan has identical features and the same score alone and in a mixed batch.

## Historical results

I compared four models across 400 trials using five-fold cross-validation grouped by borrower. After reviewing the cross-validation results, I used mean log loss to select the model. **XGBoost trial 64** had the lowest mean log loss (0.1827). Holdout scores played no part in this selection.

I trained the final model on **25,838 loans for 61 boosting rounds**. Training and holdout borrowers were separate. Earlier experiments had already used the holdout, so these results cannot serve as an independent final evaluation.

| Evaluation group | Loans | ROC-AUC | Average precision | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Full historical holdout | 6,474 | 0.9739 | 0.9772 | 0.1875 |
| Recent holdout loans in the simulated batch | 842 | 0.8405 | 0.8062 | 0.4430 |
| Other holdout loans after excluding shared borrowers | 5,566 | 0.9831 | 0.9861 | 0.1510 |

For the cohort comparison, I excluded 66 of the 5,632 other holdout loans because their borrowers also appeared in the simulated batch. The full holdout metrics include all 6,474 loans.

<details>
<summary>How to interpret the evaluation metrics</summary>

- **ROC-AUC** measures how often the model ranks a randomly chosen adverse loan above a randomly chosen non-adverse loan. Ties count as half. Higher is better.
- **Average precision** summarises how well the model keeps adverse loans near the top of its ranked list. Higher is better. The share of adverse loans in the sample also affects this metric.
- **Log loss** measures how closely the predicted probabilities match the recorded labels. It penalises confident mistakes more heavily. Lower is better.

</details>

### Payment cutoff analysis

In a separate analysis, I used **18 March 2017**, the last application date in the dataset, as a proxy cutoff. Of the 842 recent holdout loans, 368 had no eligible payment records left. I compared the same **474 remaining loans** under both conditions, keeping the model and labels fixed.

| Payment history | ROC-AUC | Average precision | Log loss |
| --- | ---: | ---: | ---: |
| All linked payments | 0.8085 | 0.7884 | 0.4830 |
| Payments dated on or before 18 March 2017 | 0.6577 | 0.5801 | 0.6399 |

The cutoff was common to all loans. Payment dates alone cannot establish when each payment status became known. **Do not use these scores for underwriting.** Evaluating future default risk would require inputs available at each lending decision, a defined prediction horizon and a fresh, later cohort with sufficient follow-up.

## Run the public tests

The [synthetic tests](tests/) run without private data or a pre-trained model. With Git and Python 3.11 installed, open Windows PowerShell and run the following commands.

```powershell
git clone https://github.com/wongkhoon/risk-model-project.git
Set-Location risk-model-project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest tests -q
```

The tests also cover missing values versus zero, incomplete API requests and invalid probabilities in drift monitoring. [GitHub Actions](.github/workflows/ci.yml) checks for personal paths, installs and verifies dependencies, and runs the tests on Windows for pushes and pull requests.

## Data privacy and reproducibility

The current snapshot of `main` excludes the private datasets, saved borrower split, XGBoost configuration, reference files and trained model. Reproducing the historical results requires the corresponding private inputs. Serving the trained model requires the saved model and its matching configuration.

<details>
<summary>Windows launchers for a configured private environment</summary>

Training reads a prepared dataset and saved split. Batch simulation also requires `loan.csv`, `payment.csv` and `clarity_underwriting_variables.csv`. The three CSVs alone are insufficient to run the full pipeline.

| Launcher | Purpose |
| --- | --- |
| [01_run_pipeline.bat](01_run_pipeline.bat) | Run training, simulation, batch scoring and monitoring. |
| [02_run_api.bat](02_run_api.bat) | Start the local API on `127.0.0.1:8000`. |
| [03_test_api.bat](03_test_api.bat) | With the API running, use a second terminal to [test a valid prediction and an incomplete record](test_api.py). |

</details>

<details>
<summary>Optional local checks before committing</summary>

Install the hooks once per clone. Run the last command after staging files to check them manually.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-tools.txt
.\.venv\Scripts\python.exe -m pre_commit install
.\.venv\Scripts\python.exe -I -B check_personal_paths.py
```

The [personal path check](check_personal_paths.py) scans the Git index. It leaves existing Git history unchanged.

</details>

## License

[MIT](LICENSE)
