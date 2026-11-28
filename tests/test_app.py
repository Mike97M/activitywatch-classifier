"""Integration test for FastAPI endpoints."""

from fastapi.testclient import TestClient
from app import app

client = TestClient(app, base_url="http://localhost")


def test_get_status():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "activitywatch" in data
    assert "classifier" in data
    assert "gemma_oracle" in data
    assert "confidence_threshold" in data
    assert "target_bucket_summary" in data
    assert "local_model" in data["gemma_oracle"]


def test_get_bucket_stats():
    response = client.get("/api/bucket-stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_events" in data
    assert "fast_classifier" in data
    assert "gemma_oracle" in data


def test_get_buckets():
    response = client.get("/api/buckets")
    assert response.status_code == 200
    data = response.json()
    assert "buckets" in data
    assert "source_buckets" in data
    assert "classified_buckets" in data


def test_update_settings():
    response = client.post("/api/settings", json={"confidence_threshold": 0.82})
    assert response.status_code == 200
    data = response.json()
    assert data["settings"]["confidence_threshold"] == 0.82


def test_correct_event():
    response = client.post(
        "/api/correct-event",
        json={
            "feature_text": "app:slack title:dev discussions",
            "correct_category": "Communication",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "trained"


def test_serve_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "ActivityWatch Classifier" in response.text


def test_llama_server_endpoints():
    response = client.post("/api/llama-server/download")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "installed"
    assert "binary_path" in data

    stop_resp = client.post("/api/llama-server/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["status"] == "stopped"


def test_rejects_cross_origin_writes_and_foreign_hosts():
    evil = client.post("/api/settings", json={"openai_url": "http://evil/v1"},
                       headers={"Origin": "http://evil.example"})
    assert evil.status_code == 403
    same = client.post("/api/settings", json={}, headers={"Origin": "http://localhost"})
    assert same.status_code == 200
    rebound = TestClient(app, base_url="http://evil.example").get("/api/buckets")
    assert rebound.status_code == 400


def test_settings_invalid_backend_and_category_sync(monkeypatch):
    import app as app_mod
    # The endpoint replaces these on the module-level objects; monkeypatch puts them back afterwards.
    for obj, attr in ((app_mod.gemma_oracle, "categories"), (app_mod.gemma_oracle, "taxonomy"),
                      (app_mod.classifier, "taxonomy"), (app_mod.classifier, "full_categories")):
        monkeypatch.setattr(obj, attr, getattr(obj, attr))

    bad = client.post("/api/settings", json={"gemma_backend": "invalid_backend"})
    assert bad.status_code == 400

    res = client.post("/api/settings", json={"categories": ["Development", "Custom Cat"]})
    assert res.status_code == 200
    oracle_tax = res.json()["settings"]["gemma_oracle"]["taxonomy"]
    assert "Custom Cat" in oracle_tax
    assert oracle_tax["Custom Cat"] == ["General Activity"]
    assert app_mod.classifier.taxonomy is app_mod.gemma_oracle.taxonomy


def test_pipeline_endpoints_and_active_task_guard(monkeypatch):
    from unittest.mock import MagicMock
    import app as app_mod
    from task_manager import Task

    # Empty source_bucket_ids -> 400
    assert client.post("/api/run-pipeline", json={"source_bucket_ids": []}).status_code == 400

    # Sync run-pipeline
    monkeypatch.setattr(app_mod.pipeline, "run", lambda **kw: {"total_events_processed": 2})
    resp = client.post("/api/run-pipeline?sync=true", json={"source_bucket_ids": ["src"]})
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"

    # Active download task blocks pipeline_run with already_running
    fake_task = Task(task_id="task_dl", task_type="download_gemma")
    fake_task.status = "running"
    monkeypatch.setattr(app_mod.task_manager, "get_active_task", lambda: fake_task)
    for endpoint, payload in (
        ("/api/run-pipeline", {"source_bucket_ids": ["src"]}),
        ("/api/classify-pending", {"target_bucket_id": "tgt", "start_time": "2026-11-01T00:00:00Z"}),
        ("/api/resync-classified", {"target_bucket_id": "tgt"}),
    ):
        r = client.post(endpoint, json=payload)
        assert r.status_code == 200
        assert r.json()["status"] == "already_running"
        assert r.json()["task_id"] == "task_dl"

    # Classify-pending forwards start_time / end_time
    monkeypatch.setattr(app_mod.task_manager, "get_active_task", lambda: None)
    mock_start = MagicMock(return_value=Task(task_id="task_cp", task_type="pipeline_run"))
    monkeypatch.setattr(app_mod.task_manager, "start_task", mock_start)
    r = client.post(
        "/api/classify-pending",
        json={"target_bucket_id": "tgt", "start_time": "2026-11-01T00:00:00Z", "end_time": "2026-11-02T00:00:00Z"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "started"
    kwargs = mock_start.call_args.kwargs["fn_kwargs"]
    assert kwargs["start_time"] == "2026-11-01T00:00:00Z"
    assert kwargs["end_time"] == "2026-11-02T00:00:00Z"
