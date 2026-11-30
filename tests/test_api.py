"""End-to-end API tests through FastAPI's TestClient."""

from __future__ import annotations

import numpy as np

from tests.conftest import FEATURES, FEATURES_B, FEATURES_C


def item(adapter, features=FEATURES, external_id=None):
    return {"adapter": adapter, "features": features, "external_id": external_id}


ROWS = [
    ("finance", FEATURES, "row-0"),
    ("logistics", FEATURES_B, "row-1"),
    ("support", FEATURES_C, "row-2"),
    ("risk", FEATURES, "row-3"),
]


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["base_model"] == {"features": 8, "classes": 4}
    assert body["residency_capacity"] == 2


def test_docs_and_openapi_available(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/adapters" in schema["paths"]


def test_predict_matches_row_at_a_time_inference(client):
    resp = client.post(
        "/predict",
        json={
            "items": [item(a, f, eid) for a, f, eid in ROWS],
            "return_probabilities": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [r["index"] for r in body["results"]] == [0, 1, 2, 3]
    assert [r["adapter"] for r in body["results"]] == [r[0] for r in ROWS]
    assert [r["external_id"] for r in body["results"]] == [r[2] for r in ROWS]
    for row in body["results"]:
        assert abs(sum(row["probabilities"]) - 1.0) < 1e-6

    # Reference: each row scored alone.
    for i, (adapter, features, _) in enumerate(ROWS):
        solo = client.post(
            "/predict", json={"items": [item(adapter, features)]}
        ).json()["results"][0]
        assert body["results"][i]["label"] == solo["label"]
        assert np.allclose(body["results"][i]["logits"], solo["logits"], atol=0, rtol=0)


def test_batch_with_more_adapters_than_capacity(make_client):
    client = make_client(capacity=1)
    items = [
        item("finance", FEATURES, "0"),
        item("logistics", FEATURES_B, "1"),
        item("support", FEATURES_C, "2"),
        item("risk", FEATURES, "3"),
        item("finance", FEATURES_B, "4"),
    ]
    resp = client.post("/predict", json={"items": items})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["results"]) == 5
    assert body["residency"]["capacity"] == 1
    assert body["residency"]["resident_count"] <= 1

    # Every row must equal the same row scored alone on a larger-cache server.
    solo = make_client(capacity=4)
    for i, it in enumerate(items):
        ref = solo.post("/predict", json={"items": [it]}).json()["results"][0]
        assert body["results"][i]["label"] == ref["label"]
        assert np.allclose(body["results"][i]["logits"], ref["logits"], atol=0, rtol=0)


def test_missing_adapter_fails_batch_with_503_and_releases_slot(client):
    resp = client.post(
        "/predict",
        json={
            "items": [item("finance"), item("does-not-exist")],
            "batch_id": "b-404",
        },
    )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "adapter_load_failed"
    assert detail["adapter"] == "does-not-exist"
    assert detail["batch_id"] == "b-404"
    snap = client.get("/adapters").json()
    assert snap["loading_count"] == 0
    assert snap["stats"]["load_failures"] >= 1
    # Reserved slot was returned: a subsequent valid batch still works.
    ok = client.post("/predict", json={"items": [item("risk")]})
    assert ok.status_code == 200


def test_corrupt_adapter_file_fails_batch(client):
    resp = client.post("/predict", json={"items": [item("broken")]})
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "adapter_load_failed"


def test_shape_mismatched_adapter_fails_cleanly(make_client, artifact_root):
    import numpy as np

    np.savez(artifact_root / "adapters" / "wrong-out.npz",
             a=np.zeros((8, 3)), b=np.zeros((3, 5)))
    client = make_client(capacity=1)
    resp = client.post("/predict", json={"items": [item("wrong-out")]})
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "adapter_load_failed"
    assert "do not match base" in detail["message"]
    snap = client.get("/adapters").json()
    assert snap["loading_count"] == 0 and snap["occupied"] == 0
    assert client.post("/predict", json={"items": [item("finance")]}).status_code == 200


def test_invalid_feature_dimension_is_400(client):
    resp = client.post("/predict", json={"items": [item("finance", [0.1, 0.2])]})
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_features"


def test_invalid_adapter_name_rejected_by_schema(client):
    resp = client.post("/predict", json={"items": [item("../etc/passwd")]})
    assert resp.status_code == 422


def test_adapters_endpoint_reports_residency(client):
    client.post(
        "/predict",
        json={"items": [item("finance"), item("logistics")]},
    )
    snap = client.get("/adapters").json()
    assert snap["capacity"] == 2
    assert snap["occupied"] == snap["resident_count"] + snap["loading_count"]
    assert snap["resident_count"] <= 2
    for row in snap["resident"]:
        assert {"name", "pins", "in_use", "rank"} <= set(row)
        assert row["pins"] == 0 and row["in_use"] is False
    assert set(snap["stats"]) >= {
        "cache_hits",
        "cache_misses",
        "loads_total",
        "load_failures",
        "evictions",
    }
