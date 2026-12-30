"""Reproduce the historical current-status model and its four registries."""
import hashlib, io, json, os, sys, importlib.metadata as md
from pathlib import Path
os.environ.update(dict.fromkeys("LOKY_MAX_CPU_COUNT OMP_NUM_THREADS OMP_THREAD_LIMIT MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS".split(),"4"))
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import log_loss, average_precision_score, roc_auc_score
from src import config as c, predict
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def store(path,value,sha=None):
    raw = value if isinstance(value,bytes) else json.dumps(value,indent=2,allow_nan=False).encode()
    if sha is not None and hashlib.sha256(raw).hexdigest()!=sha: raise ValueError("Step 16 mismatch " + path.name)
    if not path.exists():
        with path.open("xb") as f: f.write(raw)
    if path.read_bytes()!=raw: raise ValueError("Check " + path.name)
def main(data=c.CLEAN_DATA_PATH, split=c.DATA_DIR/"split.npz"):
    ref = json.loads((c.MODELS_DIR/"reference.json").read_bytes())
    if any(md.version(k)!=v for k,v in ref["versions"].items()): raise ValueError("Check versions")
    h,params = ref["sha256"],c.PRODUCTION_PARAMS_PATH
    inputs = [(c.DATASET_REGISTRY_PATH,data,h["clean_df.parquet"]),(c.HYPERPARAM_REGISTRY_PATH,params,ref["config"])]
    if digest(split)!=h["split.npz"] or any(digest(f)!=sha for _,f,sha in inputs): raise ValueError("Check inputs")
    df,cfg = pd.read_parquet(data),json.loads(params.read_bytes())
    with np.load(split,allow_pickle=False) as z: tr,ho = z["train"],z["holdout"]
    np.testing.assert_array_equal(np.sort(np.r_[tr,ho]),np.arange(len(df)))
    ids = df.anon_ssn
    if (len(tr),len(ho))!=(25838,6474) or ids.isna().any() or ids.iloc[tr].isin(ids.iloc[ho]).any(): raise ValueError("Check borrower split")
    # Fit only training borrowers. Check the saved model, baseline and all reloaded scores.
    X,y = df[cfg["feature_columns"]],df.target.to_numpy(dtype=int)
    cats = {k:X[k].cat.categories.tolist() for k in X.select_dtypes("category")}
    if cats!=cfg["categories"] or (cfg["trial_number"],cfg["num_boost_round"],X.shape[1])!=(64,61,268): raise ValueError("Check schema")
    def matrix(i,labels=None): return xgb.DMatrix(X.iloc[i],labels,enable_categorical=True,nthread=4)
    model = xgb.train(cfg["parameters"],matrix(tr,y[tr]),cfg["num_boost_round"])
    model.set_attr(categories=json.dumps(cats))
    p,t,buf = model.predict(matrix(ho)),y[ho],io.BytesIO()
    np.save(buf,p,allow_pickle=False)
    store(c.MODEL_PATH,bytes(model.save_raw(raw_format="ubj")),h["model.ubj"])
    store(c.BASELINE_PRED_PATH,buf.getvalue(),h["holdout.npy"])
    np.testing.assert_array_equal(p,predict.RiskModel().predict_batch(X.iloc[ho]))
    scores = dict(log_loss=log_loss(t,p),average_precision=average_precision_score(t,p),roc_auc=roc_auc_score(t,p))
    for k,v in scores.items(): np.testing.assert_allclose(v,ref["scores"][k],rtol=0,atol=1e-12)
    meta = dict(source=ref["source"],model="XGBoost",trial=64,rounds=61,train=len(tr),holdout=len(ho),split_sha256=h["split.npz"])
    store(c.TRAIN_METRICS_PATH,dict(**meta,historical_holdout=scores,versions=ref["versions"]))
    outputs = [(c.MODEL_REGISTRY_PATH,c.MODEL_PATH,h["model.ubj"]),(c.BASELINE_REGISTRY_PATH,c.BASELINE_PRED_PATH,h["holdout.npy"])]
    for reg,file,sha in inputs+outputs:
        if digest(file)!=sha: raise ValueError("Changed " + file.name)
        store(reg,[dict(**meta,file=file.name,sha256_hash=sha,file_size_bytes=file.stat().st_size)])
    print("Trial 64 | 61 rounds | Matched 6474 historical holdout scores",scores)
if __name__=="__main__": main(*map(Path,sys.argv[1:]))
