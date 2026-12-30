# Loan status classification with XGBoost

This independent extension classifies recorded loan status from linked loan, underwriting and payment data. A loan with only two rejected payments of 100 and 200 must retain both attempts and their total of 300, whether scored alone or in a batch.

For local checks, run python -m pip install -r requirements-tools.txt and python -m pre_commit install in each clone.
Run python -I -B check_personal_paths.py before publishing if you bypass hooks.
CI checks the current snapshot after a push. Existing history stays public.

## Run the tests on Windows with Python 3.11

    py -3.11 -m venv .venv
    ./.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
    ./.venv/Scripts/python.exe -m pytest tests

Synthetic tests cover payment totals, individual and batch scoring, missing versus zero, FastAPI validation and drift monitoring. The full pipeline and live API require private inputs or models excluded here.

## Historical results and limitations

Of 400 trials across four models, XGBoost trial 64 had the lowest mean log loss in five-fold borrower cross-validation. The final fit used 25,838 loans and 61 rounds.

The previously used holdout of 6,474 loans yielded ROC-AUC 0.9739, average precision 0.9772 and log loss 0.1875. ROC-AUC was 0.8405 on 842 recent loans and 0.9831 on 5,566 other loans with no shared borrowers.

Using the last application day (18 March 2017) as a proxy cutoff left 474 recent loans with eligible payments. On those same loans, removing later payments reduced ROC-AUC from 0.8085 to 0.6577 with the model and labels fixed.

Payment dates cannot show when statuses became known. Do not use these scores for underwriting. Predicting future default requires decision-time inputs, a defined horizon and a fresh later cohort.
