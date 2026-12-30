import asyncio
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import app as api
from src import feature_engineering as fe
from src import predict
from src.monitoring import check_prediction_drift as drift

ROW = dict(fpStatus="ok", clearfraudscore=0, cnt_pymtStatus_Rejected=0, sum_pymtAmt_Rejected=0, cnt_pymtStatus_Complete=1)
NULL = dict(ROW, clearfraudscore=None)
missing = {k: v for k, v in ROW.items() if k != "clearfraudscore"}
INVALID = dict(empty=[], blank=[{}], unrelated=[{"other":1}], wrong_shape=ROW, missing=[missing],
           extra=[dict(ROW,extra=1)], unknown=[dict(ROW,fpStatus="__UNKNOWN__")], text=[dict(ROW,clearfraudscore="bad")],
           all_null=[dict.fromkeys(ROW)], mixed_empty=[ROW,{}], mixed_missing=[ROW,missing])


@pytest.fixture
def model(tmp_path, monkeypatch):
    # The label depends on missing versus zero. Reload from temporary files.
    x = pd.DataFrame([ROW, NULL] * 8)
    x["fpStatus"] = pd.Categorical(["ok", "retry", "retry", "ok"] * 4)
    dm = xgb.DMatrix(x, label=[0, 1] * 8, enable_categorical=True, nthread=1)
    booster = xgb.train(dict(objective="binary:logistic", tree_method="hist", nthread=1), dm, 2)
    cats = {"fpStatus": ["ok", "retry"]}
    booster.set_attr(categories=json.dumps(cats))
    raw = booster.save_raw(raw_format="ubj")
    (tmp_path / "risk_model_xgboost_v1.ubj").write_bytes(raw)
    config = tmp_path / "best_params_xgboost_v1.json"
    cfg = dict(feature_columns=list(x), categories=cats, xgboost_version=xgb.__version__, source_model_sha256=hashlib.sha256(raw).hexdigest())
    config.write_text(json.dumps(cfg), encoding="ascii")
    monkeypatch.setattr(fe, "PRODUCTION_PARAMS_PATH", config)
    monkeypatch.setattr(predict, "MODELS_DIR", tmp_path)
    scorer = predict.RiskModel()
    monkeypatch.setattr(api, "get_model_instance", lambda: scorer)
    return scorer


def test_rejected_alone_and_in_batch(model):
    loans = pd.DataFrame(dict(loanId=["A", "B"], clarityFraudId=[1, 2], fpStatus=["retry", "ok"]))
    cu = pd.DataFrame(dict(underwritingid=[1, 2], clearfraudscore=[None, 0]))
    pay = pd.DataFrame(dict(loanId=["A", "A", "B"], paymentDate=pd.date_range("2026-01-01", periods=3),
        paymentStatus=["Rejected", "Rejected", "Complete"], paymentAmount=[100, 200, 50],
        principal=[90, 180, 45], fees=[10, 20, 5], isCollection=False, paymentReturnCode=None))
    one, _ = fe.build_features(loans[:1], pay[:2], cu[:1])
    both, ids = fe.build_features(loans, pay, cu)
    assert ids.loanId.tolist() == ["A", "B"] and one.equals(both[:1])
    assert (one.cnt_pymtStatus_Rejected[0], one.sum_pymtAmt_Rejected[0], one.cnt_pymtStatus_Complete[0]) == (2, 300, 0)
    assert pd.isna(one.clearfraudscore[0]) and both.clearfraudscore[1] == 0
    assert model.predict_single(one.iloc[0].to_dict()) == model.predict_batch(both.iloc[:, ::-1])[0]
    with pytest.raises(KeyError):
        fe.build_features(loans, pay, cu.drop(columns="clearfraudscore"))


def check(data, expected=None):
    events = []

    async def receive():
        return {'type': 'http.request', 'body': json.dumps(data, allow_nan=False).encode()}

    async def send(event):
        events.append(event)
    scope = dict(type='http', method='POST', path='/predict-batch', query_string=b'', headers=[(b'content-type', b'application/json')])
    asyncio.run(api.app(scope, receive, send))
    status, body = (events[0]['status'], json.loads(b''.join((e['body'] for e in events[1:]))))
    if expected is None:
        ok = status in (400, 422) and 'detail' in body and ('predictions' not in body)
    else:
        ok = status == 200 and np.array_equal(body.get('predictions'), expected)
    assert ok, (status, body)


def test_api_zero_and_null(model):
    expected = [model.predict_single(x) for x in (ROW, NULL)]
    assert expected[0] < expected[1]
    check([ROW, NULL], expected)


@pytest.mark.parametrize("case", list(INVALID))
def test_api_rejects_invalid_records(model, case):
    check(INVALID[case])


def test_drift_controls():
    assert drift([0] * 10, [0] * 10)["drift_detected"] is False
    assert drift([0] * 10, [1] * 10)["drift_detected"] is True


@pytest.mark.parametrize("bad", [[], [0.5, np.nan], [0.5, np.inf], [-0.1], [1.1], [[0.2], [0.8]]])
@pytest.mark.parametrize("side", [0, 1], ids=["baseline", "batch"])
def test_invalid_probabilities(side, bad, monkeypatch):
    monkeypatch.setattr("src.monitoring.ks_2samp", lambda *a: pytest.fail("Invalid input reached KS"))
    args = (bad, [0.5]) if side == 0 else ([0.5], bad)
    with pytest.raises(ValueError):
        drift(*args)


# Synthetic loan with two rejections, alone and with 119 other loans.
@pytest.mark.parametrize("pair,counts", [
    ([False, False], [0, 2]), ([True, True], [2, 0]), ([np.bool_(True), False], [1, 1]),
    ([None, None], None), (None, None),
] + [([False, bad], None) for bad in (None, pd.NA, np.nan, 0, 1, 0.0, 1.0, "", "0", "1", "True", "False", "yes")])
def test_collection_flags(pair, counts, tmp_path, monkeypatch):
    fields = ["cnt_pymtStatus_Rejected", "sum_pymtAmt_Rejected", "cnt_custom", "cnt_non custom"]
    cfg = tmp_path / "schema.json"
    cfg.write_text(json.dumps(dict(feature_columns=fields, categories={})))
    monkeypatch.setattr(fe, "PRODUCTION_PARAMS_PATH", cfg)
    for n in (1, 120):
        ids = list(range(1, n + 1))
        loans = pd.DataFrame(dict(loanId=ids, clarityFraudId=ids))
        cu = pd.DataFrame(dict(underwritingid=ids, clearfraudscore=0))
        pay = pd.DataFrame(dict(loanId=[1] + ids, paymentDate=pd.date_range("2026-01-01", periods=n+1),
            paymentStatus=["Rejected"]*2 + ["Complete"]*(n-1), paymentAmount=[100, 200] + [50]*(n-1),
            principal=[90, 180] + [45]*(n-1), fees=[10, 20] + [5]*(n-1), paymentReturnCode=None))
        if pair is not None:
            pay["isCollection"] = pd.Series(pair + [i % 2 == 0 for i in ids[1:]], dtype=object)
        if counts is None:
            with pytest.raises(ValueError, match="isCollection"):
                fe.build_features(loans, pay, cu)
        else:
            x, keys = fe.build_features(loans, pay, cu)
            assert len(x) == n
            assert x.loc[keys.loanId == 1].values.tolist() == [[2, 300] + counts]
