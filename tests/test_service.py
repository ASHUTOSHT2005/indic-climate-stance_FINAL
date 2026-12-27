import base64
import csv
import io

import pytest
from fastapi.testclient import TestClient

from src.api_server import create_app


@pytest.fixture
def client():
    calls = []

    def model(texts):
        calls.append(texts)
        return [
            {
                "label": "Pro",
                "confidence": 0.75,
                "probabilities": {"Pro": 0.75, "Neutral": 0.2, "Anti": 0.05},
            }
            for _ in texts
        ]

    app = create_app(lambda: model)
    with TestClient(app) as c:
        c.calls = calls
        yield c
    assert app.state.model is None


def test_startup(client):
    assert client.get("/health").json()["model_loaded"]
    assert "/app.js" in client.get("/").text
    assert client.get("/app.js").is_success
    cold = TestClient(create_app())
    assert cold.get("/health").status_code == 503
    assert cold.post("/predict", json={"text": "hi"}).status_code == 503


def test_batch(client):
    a, b = "जलवायु परिवर्तन", "জলবায়ু পরিবর্তন"
    assert client.post("/predict", json={"text": a}).json()["label"] == "Pro"
    response = client.post("/batch_predict", json={"texts": [a, b, a]})
    assert len(response.json()["predictions"]) == 3
    assert client.calls == [[a], [a, b]]


def test_csv(client):
    r = client.post(
        "/predict_csv",
        files={"file": ("x.csv", '\ufeffkey,body\r\n001,"a,b"\r\n002,"a,b"')},
        data={"id_column": "key", "text_column": "body", "group_id": "G1"},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["output_filename"] == "output_G1.csv"
    raw = base64.b64decode(data["csv_download"].split(",")[1]).decode()
    assert list(csv.reader(io.StringIO(raw))) == [
        ["Id", "label"],
        ["001", "Pro"],
        ["002", "Pro"],
    ]
    assert client.calls == [["a,b"]]


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "Id,text\n",
        "Id,text\n1, ",
        "Id,text\n=x,hello",
        "Id,text\n1,hi,bad",
        "Id,id\n1,2",
        b"\xff",
        "Id,text\n" + ("1,text\n" * 101),
    ],
)
def test_invalid_csv(client, payload):
    assert client.post(
        "/predict_csv", files={"file": ("x.csv", payload)}
    ).status_code in (400, 413)
    assert not client.calls


def test_limits(client):
    for text in [" ", "x" * 2001]:
        assert client.post("/predict", json={"text": text}).status_code == 422
    assert client.post("/batch_predict", json={"texts": ["x"] * 33}).status_code == 422
    assert (
        client.post(
            "/predict_csv", files={"file": ("x.csv", "x" * 1100000)}
        ).status_code
        == 413
    )
    assert (
        client.post(
            "/predict_csv",
            data={"group_id": "../outside"},
            files={"file": ("x.csv", "Id,text\na,b")},
        ).status_code
        == 400
    )
    assert not client.calls


def test_rate(client):
    statuses = [
        client.post("/predict", json={"text": "a"}).status_code for _ in range(21)
    ]
    assert statuses == [200] * 20 + [429]
    assert client.get("/health").status_code == 200
