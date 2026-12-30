"""PMR-001. Verify that a loan with only rejected attempts retains its payment history."""

import pandas as pd

from src.feature_engineering import _aggregate_payments


def test_rejected_only_loan_keeps_history():
    # Loan B supplies a completed payment so the totals table is nonempty.
    # Loan A has two rejected attempts and no successful payments.
    payments = pd.DataFrame(
        {
            "loanId": ["A", "A", "B"],
            "paymentDate": pd.to_datetime(["2026-01-01", "2026-01-08", "2026-01-01"]),
            "paymentStatus": ["Rejected", "Rejected", "Complete"],
            "paymentAmount": [100, 200, 50],
            "principal": [90, 180, 45],
            "fees": [10, 20, 5],
            "isCollection": [False, False, False],
            "paymentReturnCode": ["R01", "R01", None],
        }
    )

    result = _aggregate_payments(payments)

    # Require exactly one row for A and check the rejected count and amount together.
    fields = ["cnt_pymtStatus_Rejected", "sum_pymtAmt_Rejected"]
    actual = result.loc[result["loanId"] == "A", fields].to_numpy().tolist()
    assert actual == [[2, 300]], f"Loan A expected [[2, 300]] for [count, amount], got {actual}"
