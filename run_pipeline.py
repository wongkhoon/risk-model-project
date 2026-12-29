import json
from pathlib import Path
from src import config as c, train
if __name__ == "__main__":
    paths = c.PROJECT_ROOT.with_name(c.PROJECT_ROOT.name+".inputs.json")
    data, split, raw = map(Path,json.loads(paths.read_bytes())) if paths.exists() else (c.CLEAN_DATA_PATH,c.DATA_DIR/"split.npz",c.RAW_DATA_DIR)
    c.RAW_LOAN_DATA_PATH, c.RAW_ACH_DATA_PATH, c.RAW_UNDERWRITING_DATA_PATH = raw/"loan.csv",raw/"payment.csv",raw/"clarity_underwriting_variables.csv"
    from src import build_simulated_batch, inference_pipeline
    import run_monitoring
    train.main(data,split)
    for step in (build_simulated_batch,inference_pipeline,run_monitoring): step.main()
