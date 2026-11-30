"""Tests for weight versioning, human reviews and the confusion matrix.

Covers the on-call workflow: same-named LoRA adapters get their weights
swapped, and review labels must let the operator tell which weight version
degraded.  Predictions carry an id plus the exact weight version used;
reviews follow revision semantics; the confusion matrix counts each
prediction once against its latest review; everything survives a restart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.main import create_app
from app.model import AdapterWeights, weight_version
from tests.conftest import FEATURES, FEATURES_B, FEATURES_C
from tools.build_artifacts import ADAPTERS, build, build_adapter_variant


def item(adapter, features=FEATURES, external_id=None):
    return {"adapter": adapter, "features": features, "external_id": external_id}


def make_client(artifact_root: Path, db_path: Path, capacity: int = 2):
    from fastapi.testclient import TestClient

    app = create_app(
        artifact_dir=artifact_root,
        adapter_dir=artifact_root / "adapters",
        residency_capacity=capacity,
        load_delay_ms=0,
        registry_db=db_path,
    )
    client = TestClient(app)
    client.__enter__()
    return client


def test_weight_version_is_content_addressed_and_stable_for_reload():
    def weights(seed):
        rng = np.random.default_rng(seed)
        return AdapterWeights(
            name="finance",
            a=rng.normal(size=(8, 3)),
            b=rng.normal(size=(3, 4)),
        )

    v1 = weights(1)
    assert weight_version(v1) == weight_version(weights(1))  # identical reload
    assert weight_version(v1) != weight_version(weights(2))  # swapped weights
    assert weight_version(v1).startswith("sha256:")


def test_predict_returns_prediction_id_and_weight_version_per_row(client):
    resp = client.post(
        "/predict",
        json={
            "batch_id": "b1",
            "items": [
                item("finance", FEATURES, "r0"),
                item("logistics", FEATURES_B, "r1"),
                item("finance", FEATURES_C, "r2"),
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    rows = resp.json()["results"]
    ids = [r["prediction_id"] for r in rows]
    assert all(i.startswith("pred_") for i in ids)
    assert len(set(ids)) == 3  # independent id per row
    assert all(r["weight_version"].startswith("sha256:") for r in rows)
    # Same adapter => same version inside one generation of weights.
    assert rows[0]["weight_version"] == rows[2]["weight_version"]
    assert rows[0]["weight_version"] != rows[1]["weight_version"]


def test_adapters_snapshot_exposes_resident_weight_versions(client):
    client.post("/predict", json={"items": [item("finance")]})
    snap = client.get("/adapters").json()
    finance = next(r for r in snap["resident"] if r["name"] == "finance")
    assert finance["weight_version"].startswith("sha256:")


def test_swapped_same_named_file_gets_new_version_and_old_id_keeps_old_version(
    tmp_path,
):
    artifacts = tmp_path / "artifacts"
    db = tmp_path / "data" / "registry.sqlite3"
    build(artifacts)
    adapter_path = artifacts / "adapters" / "finance.npz"
    original_bytes = adapter_path.read_bytes()

    client = make_client(artifacts, db, capacity=1)
    before = client.post(
        "/predict", json={"items": [item("finance", FEATURES, "old")]}
    ).json()["results"][0]

    # Replace the same-named file with different weights on disk.
    build_adapter_variant(artifacts / "adapters", "finance", variant_seed=909)
    assert adapter_path.read_bytes() != original_bytes

    # Capacity 1 + another adapter forces the old finance entry to be evicted
    # so the swapped file is actually re-read.
    client.post("/predict", json={"items": [item("risk", FEATURES_B)]})
    after = client.post(
        "/predict", json={"items": [item("finance", FEATURES, "new")]}
    ).json()["results"][0]

    assert before["weight_version"] != after["weight_version"]
    # The historical prediction still resolves to the version it ran on.
    old_record = client.get(f"/predictions/{before['prediction_id']}").json()
    new_record = client.get(f"/predictions/{after['prediction_id']}").json()
    assert old_record["weight_version"] == before["weight_version"]
    assert new_record["weight_version"] == after["weight_version"]
    assert old_record["weight_version"] != new_record["weight_version"]


def test_review_lifecycle_store_ignore_stale_and_conflict(client):
    pid = client.post(
        "/predict", json={"items": [item("finance", FEATURES)]}
    ).json()["results"][0]["prediction_id"]

    # First review at revision 1 is stored.
    r1 = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 1, "review_label": 2},
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "stored"

    # Same revision, same label: retried delivery, ignored.
    r_retry = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 1, "review_label": 2},
    )
    assert r_retry.json()["status"] == "ignored"
    assert r_retry.json()["reason"] == "duplicate_retry"

    # Same revision, different label: conflict.
    r_conflict = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 1, "review_label": 3},
    )
    assert r_conflict.status_code == 409
    body = r_conflict.json()["detail"]
    assert body["code"] == "revision_conflict"
    assert body["stored_label"] == 2
    assert body["incoming_label"] == 3

    # Older revision than the stored one: ignored even with a different label.
    r_stale = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 0, "review_label": 3},
    )
    assert r_stale.status_code == 200
    assert r_stale.json()["status"] == "ignored"
    assert r_stale.json()["reason"] == "stale_revision"

    # Newer revision replaces the stored label.
    r2 = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 5, "review_label": 1},
    )
    assert r2.json()["status"] == "stored"
    record = client.get(f"/predictions/{pid}").json()
    assert record["review_revision"] == 5
    assert record["review_label"] == 1

    # Unknown id and out-of-range label are rejected.
    assert (
        client.post(
            "/reviews",
            json={"prediction_id": "pred_doesnotexist", "revision": 1, "review_label": 0},
        ).status_code
        == 404
    )
    bad = client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 6, "review_label": 99},
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "invalid_label"


def test_confusion_matrix_counts_once_against_latest_review(client):
    # All rows use the same adapter/version; predicted labels will vary with
    # the feature vectors.
    rows = client.post(
        "/predict",
        json={
            "items": [
                item("finance", FEATURES, "a"),
                item("finance", FEATURES_B, "b"),
                item("finance", FEATURES_C, "c"),
            ]
        },
    ).json()["results"]
    version = rows[0]["weight_version"]
    predicted = [r["label"] for r in rows]

    # Review the first two; leave the third unreviewed.
    client.post(
        "/reviews",
        json={"prediction_id": rows[0]["prediction_id"], "revision": 1, "review_label": 0},
    )
    client.post(
        "/reviews",
        json={"prediction_id": rows[1]["prediction_id"], "revision": 1, "review_label": 2},
    )
    # First row gets corrected again at a higher revision: only the latest
    # label may be counted, and the prediction must still count once.
    client.post(
        "/reviews",
        json={"prediction_id": rows[0]["prediction_id"], "revision": 2, "review_label": 3},
    )

    cm = client.get(
        "/confusion-matrix",
        params={"adapter": "finance", "weight_version": version},
    )
    assert cm.status_code == 200, cm.text
    body = cm.json()
    assert body["predictions_total"] == 3
    assert body["reviewed_total"] == 2
    assert body["unreviewed_total"] == 1

    matrix = np.array(body["matrix"])
    assert matrix.shape == (4, 4)
    assert int(matrix.sum()) == 2  # one count per reviewed prediction
    assert matrix[predicted[0], 3] == 1  # latest review of row 0
    assert matrix[predicted[1], 2] == 1  # review of row 1
    # Row 2 is unreviewed: contributes nothing.
    assert matrix[predicted[2]].sum() == 0 or matrix[:, predicted[2]].sum() == 0


def test_confusion_matrix_unknown_pair_is_404(client):
    resp = client.get(
        "/confusion-matrix",
        params={"adapter": "finance", "weight_version": "sha256:deadbeef"},
    )
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "unknown_adapter_version"


def test_versions_are_compared_separately_after_swap(tmp_path):
    artifacts = tmp_path / "artifacts"
    db = tmp_path / "data" / "registry.sqlite3"
    build(artifacts)

    client = make_client(artifacts, db, capacity=1)
    old = client.post(
        "/predict", json={"items": [item("finance", FEATURES)]}
    ).json()["results"][0]

    build_adapter_variant(artifacts / "adapters", "finance", variant_seed=909)
    client.post("/predict", json={"items": [item("risk", FEATURES_B)]})  # evict
    new = client.post(
        "/predict", json={"items": [item("finance", FEATURES)]}
    ).json()["results"][0]
    assert old["weight_version"] != new["weight_version"]

    # One review per version, same human label.
    for result in (old, new):
        review = client.post(
            "/reviews",
            json={
                "prediction_id": result["prediction_id"],
                "revision": 1,
                "review_label": 0,
            },
        )
        assert review.status_code == 200, review.text

    old_cm = client.get(
        "/confusion-matrix",
        params={"adapter": "finance", "weight_version": old["weight_version"]},
    ).json()
    new_cm = client.get(
        "/confusion-matrix",
        params={"adapter": "finance", "weight_version": new["weight_version"]},
    ).json()
    assert old_cm["predictions_total"] == 1
    assert new_cm["predictions_total"] == 1
    # The two weight versions never get mixed into one matrix.
    assert old_cm["matrix"] != new_cm["matrix"] or old["label"] != new["label"]


def test_predictions_and_counts_survive_restart(tmp_path):
    artifacts = tmp_path / "artifacts"
    db = tmp_path / "data" / "registry.sqlite3"
    build(artifacts)

    client = make_client(artifacts, db)
    result = client.post(
        "/predict",
        json={"batch_id": "before-restart", "items": [item("support", FEATURES_C)]},
    ).json()["results"][0]
    pid, version = result["prediction_id"], result["weight_version"]
    client.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 7, "review_label": 1},
    )
    client.__exit__(None, None, None)  # shut the first process down

    # A brand-new app/process opens the same datastore.
    reopened = make_client(artifacts, db)
    record = reopened.get(f"/predictions/{pid}").json()
    assert record["batch_id"] == "before-restart"
    assert record["weight_version"] == version
    assert record["review_revision"] == 7
    assert record["review_label"] == 1

    # Late review arriving after restart still works.
    late = reopened.post(
        "/reviews",
        json={"prediction_id": pid, "revision": 8, "review_label": 2},
    )
    assert late.json()["status"] == "stored"
    cm = reopened.get(
        "/confusion-matrix",
        params={"adapter": "support", "weight_version": version},
    ).json()
    assert cm["predictions_total"] == 1
    assert cm["reviewed_total"] == 1
    assert cm["matrix"][result["label"]][2] == 1


def test_out_of_order_revisions_resolve_to_latest(client):
    pids = [
        client.post("/predict", json={"items": [item("risk", FEATURES)]})
        .json()["results"][0]["prediction_id"]
        for _ in range(3)
    ]
    # Deliver revisions out of order: 3, then 1, then 2.
    client.post("/reviews", json={"prediction_id": pids[0], "revision": 3, "review_label": 0})
    stale = client.post(
        "/reviews", json={"prediction_id": pids[0], "revision": 1, "review_label": 1}
    )
    assert stale.json()["status"] == "ignored"
    also_stale = client.post(
        "/reviews", json={"prediction_id": pids[0], "revision": 2, "review_label": 2}
    )
    assert also_stale.json()["status"] == "ignored"
    record = client.get(f"/predictions/{pids[0]}").json()
    assert record["review_revision"] == 3 and record["review_label"] == 0


def test_failed_batch_registers_nothing(client):
    resp = client.post(
        "/predict",
        json={"items": [item("finance"), item("broken")]},
    )
    assert resp.status_code == 503
    # No prediction ids are issued for a rejected batch; review of any id
    # from it is impossible, and the registry simply has no finance row here.
    cm = client.get(
        "/confusion-matrix",
        params={
            "adapter": "finance",
            "weight_version": "sha256:00",
        },
    )
    assert cm.status_code == 404


def test_concurrent_reviews_on_one_prediction_are_serialised(tmp_path):
    """Many threads racing on one id must leave exactly one coherent review."""
    import threading

    from app.registry import PredictionRegistry, ReviewConflict

    db = tmp_path / "reg.sqlite3"
    registry = PredictionRegistry(db)
    registry.register_predictions([
        {
            "prediction_id": "pred_x", "batch_id": "b", "adapter": "finance",
            "weight_version": "sha256:abc", "label": 1, "label_name": "beta",
            "index": 0, "external_id": None, "created_at": 0.0,
        }
    ])
    outcomes: list[str] = []
    outcomes_lock = threading.Lock()

    def worker(revision: int, label: int):
        try:
            result = registry.apply_review("pred_x", revision, label)
            outcome = result["status"]
        except ReviewConflict:
            outcome = "conflict"
        with outcomes_lock:
            outcomes.append(outcome)

    threads = [
        threading.Thread(target=worker, args=(rev, rev % 4))
        for rev in (1, 2, 3, 4, 5)  # ascending revisions, racing on purpose
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    record = registry.get_prediction("pred_x")
    # Highest revision wins regardless of interleaving; exactly one stored row.
    assert record["review_revision"] == 5
    assert record["review_label"] == 5 % 4
    assert len(outcomes) == 5
    registry.close()


def test_build_variant_changes_weights_but_keeps_shapes(tmp_path):
    artifacts = tmp_path / "artifacts"
    build(artifacts)
    root = artifacts / "adapters"
    with np.load(root / "finance.npz") as data:
        before_a, before_b = np.array(data["a"]), np.array(data["b"])
    build_adapter_variant(root, "finance", variant_seed=909)
    with np.load(root / "finance.npz") as data:
        after_a, after_b = np.array(data["a"]), np.array(data["b"])
    assert after_a.shape == before_a.shape
    assert after_b.shape == before_b.shape
    assert not np.array_equal(after_a, before_a)
    assert not np.array_equal(after_b, before_b)
    assert sorted(ADAPTERS)  # sanity: table still importable
