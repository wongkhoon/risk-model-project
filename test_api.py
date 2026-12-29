import json, http.client
from src.predict import get_model_instance
if __name__ == "__main__":
    model = get_model_instance()
    missing = dict.fromkeys(set(model.expected_features)-{"clearfraudscore"})
    row = dict(missing,clearfraudscore=0)
    for batch,status,expected in [([row],200,[model.predict_single(row)]),([row,missing],400,None)]:
        conn = http.client.HTTPConnection("127.0.0.1",8000,timeout=30)
        conn.request("POST","/predict-batch",json.dumps(batch),{"Content-Type":"application/json"})
        with conn.getresponse() as res:
            if res.status!=status or json.load(res).get("predictions")!=expected: raise ValueError("API mismatch")
        conn.close()
    print("API PASS | Synthetic prediction and incomplete record")
