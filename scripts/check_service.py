"""Test a running service without installing any dependencies."""

import base64
import csv
import io
import json
import math
import sys
from urllib.request import Request, urlopen


def check(base):
    def call(path, body=None, kind="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        with urlopen(
            Request(base.rstrip("/") + path, data=body, headers={"Content-Type": kind}),
            timeout=180,
        ) as r:
            return json.load(r)

    assert call("/health")["model_loaded"]
    hi = "हमें सौर ऊर्जा अपनानी चाहिए।"
    bn = "আমাদের সৌরশক্তি ব্যবহার করা উচিত।"
    first = call("/predict", {"text": hi})
    rows = call("/batch_predict", {"texts": [hi, bn, hi]})["predictions"]
    assert len(rows) == 3 and rows[0] == rows[2] and rows[0]["label"] == first["label"]
    for row in [first, *rows]:
        probs = row["probabilities"]
        assert set(probs) == {"Pro", "Anti", "Neutral"}
        assert max(probs, key=probs.get) == row["label"]
        assert math.isclose(sum(probs.values()), 1, abs_tol=1e-5)
    body = (
        '--sample\r\nContent-Disposition: form-data; name="file"; filename="sample.csv"\r\n'
        f"Content-Type: text/csv\r\n\r\nId,text\r\n001,{hi}\r\n002,{bn}\r\n--sample--\r\n"
    )
    result = call("/predict_csv", body.encode(), "multipart/form-data; boundary=sample")
    contents = base64.b64decode(result["csv_download"].split(",")[1]).decode()
    assert list(csv.reader(io.StringIO(contents))) == [
        ["Id", "label"],
        ["001", rows[0]["label"]],
        ["002", rows[1]["label"]],
    ]
    print("Health, single, batch and CSV checks passed.")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860")
