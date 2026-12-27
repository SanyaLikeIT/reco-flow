import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from recoflow.api.app import create_app
from recoflow.api.database import Interaction, Outbox, make_engine
from recoflow.api.events import EventConflict, dispatch_outbox, process_event
from recoflow.api.schemas import InteractionEvent
from recoflow.api.seed import seed_database
from recoflow.api.settings import Settings
from recoflow.artifacts import save_model
from recoflow.data import digest_file
from recoflow.models.classical import Popular


@pytest.fixture
def serving(tmp_path, tiny_frame):
    prepared = tmp_path / "prepared"
    artifacts = tmp_path / "artifacts"
    prepared.mkdir()
    frame = tiny_frame[tiny_frame.groupby("user_id").cumcount().lt(3)].copy()
    frame.to_csv(prepared / "interactions.csv", index=False)
    items = [
        {
            "item_id": i,
            "parent_asin": f"ASIN{i}",
            "domain": "All_Beauty" if i <= 4 else "Health_and_Personal_Care",
            "title": f"ASIN{i}",
        }
        for i in range(1, 9)
    ]
    (prepared / "items.json").write_text(json.dumps(items))
    selections = []
    for mode, domain in [("cross", None), ("single", "All_Beauty")]:
        selection = {
            "id": f"{mode}:{domain + ':' if domain else ''}popular",
            "path": mode,
            "model": "popular",
            "history_mode": mode,
            "domain": domain,
            "validation": [],
        }
        save_model(Popular().fit(frame, 8), artifacts / mode, selection)
        selections.append(selection)
    frozen = {
        "selections": selections,
        "data_sha256": digest_file(prepared / "interactions.csv"),
        "items_sha256": digest_file(prepared / "items.json"),
        "artifact_sha256": {
            str(path.relative_to(artifacts)): digest_file(path)
            for directory in [artifacts / "cross", artifacts / "single"]
            for path in directory.iterdir()
        },
    }
    (artifacts / "freeze.json").write_text(json.dumps(frozen))
    url = f"sqlite:///{tmp_path / 'application.sqlite'}"
    seed_database(prepared, url)
    return Settings(database_url=url, artifact_dir=artifacts, prepared_dir=prepared)


def test_endpoints_validation_and_personalization(serving):
    with TestClient(create_app(serving)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 200
        assert len(client.get("/models").json()) == 2
        assert len(client.get("/domains").json()) == 2
        user = client.get("/users").json()[0]
        history = client.get(f"/users/{user}/history").json()
        assert len(history) == 3
        assert all(row["source"] == "offline_train" for row in history)
        response = client.get(
            "/recommendations", params={"user_id": user, "model": "cross:popular", "k": 5}
        )
        assert response.status_code == 200
        recommended = response.json()["items"]
        assert not {row["item_id"] for row in recommended} & {
            row["item"]["item_id"] for row in history
        }
        assert (
            client.get("/recommendations", params={"user_id": user, "model": "unknown"}).status_code
            == 404
        )
        assert (
            client.get(
                "/recommendations", params={"user_id": user, "model": "cross:popular", "k": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/recommendations",
                params={
                    "user_id": user,
                    "model": "single:All_Beauty:popular",
                    "domain": "Health_and_Personal_Care",
                },
            ).status_code
            == 422
        )
        assert client.get("/users/unknown/history").status_code == 404
        assert client.get("/users", params={"limit": 501}).status_code == 422
        assert client.get("/evaluations").status_code == 200
        assert client.get("/openapi.json").json()["info"]["title"] == "RecoFlow API"


def test_interaction_idempotency_conflict_and_invalid_payloads(serving):
    with TestClient(create_app(serving)) as client:
        user = client.get("/users").json()[0]
        value = InteractionEvent(user_id=user, item_id=8).model_dump(mode="json")
        assert client.post("/interactions", json=value).json()["status"] == "recorded"
        assert client.post("/interactions", json=value).json()["status"] == "duplicate"
        assert len(client.get(f"/users/{user}/history").json()) == 4
        assert client.post("/interactions", json={**value, "item_id": 7}).status_code == 409
        assert (
            client.post(
                "/interactions", json={**value, "event_id": str(uuid4()), "item_id": 9999}
            ).status_code
            == 404
        )
        for invalid in [
            {**value, "schema_version": 2},
            {**value, "item_id": 0},
            {**value, "user_id": "invalid"},
            {**value, "event_type": "purchase"},
            {**value, "extra": "field"},
            {**value, "occurred_at": "2020-01-01T00:00:00"},
            {**value, "occurred_at": (datetime.now(UTC) + timedelta(days=1)).isoformat()},
        ]:
            assert client.post("/interactions", json=invalid).status_code == 422
        assert client.get("/metrics").json()["outbox_pending"] == 0


class ProducerStub:
    def __init__(self, acknowledge=True):
        self.acknowledge = acknowledge
        self.messages = []

    def produce(self, topic, key, value, on_delivery):
        self.messages.append((topic, key, value))
        if self.acknowledge:
            on_delivery(None, None)

    def flush(self, timeout):
        return 0


def test_kafka_outbox_acknowledgement_and_consumer_idempotency(serving):
    settings = Settings(**{**serving.__dict__, "events_mode": "kafka"})
    with TestClient(create_app(settings)) as client:
        user = client.get("/users").json()[0]
        event = InteractionEvent(user_id=user, item_id=8)
        value = event.model_dump(mode="json")
        assert client.post("/interactions", json=value).json()["status"] == "queued"
        assert client.post("/interactions", json=value).json()["status"] == "duplicate"
        assert client.post("/interactions", json={**value, "item_id": 7}).status_code == 409
        assert len(client.get(f"/users/{user}/history").json()) == 3
        engine = make_engine(settings.database_url)
        with pytest.raises(RuntimeError, match="not acknowledged"):
            dispatch_outbox(engine, ProducerStub(False), "events")
        assert client.get("/metrics").json()["outbox_pending"] == 1
        producer = ProducerStub()
        assert dispatch_outbox(engine, producer, "events") == 1
        assert dispatch_outbox(engine, producer, "events") == 0
        parsed = InteractionEvent.model_validate_json(producer.messages[0][2])
        with Session(engine) as session, session.begin():
            assert process_event(session, parsed) is True
        with Session(engine) as session, session.begin():
            assert process_event(session, parsed) is False
        with Session(engine) as session, session.begin():
            with pytest.raises(EventConflict):
                process_event(session, parsed.model_copy(update={"item_id": 7}))
        assert len(client.get(f"/users/{user}/history").json()) == 4
        assert client.get("/metrics").json()["outbox_pending"] == 0
        engine.dispose()


def test_seed_is_idempotent_and_rejects_changed_dataset(serving):
    seed_database(serving.prepared_dir, serving.database_url)
    engine = make_engine(serving.database_url)
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Interaction)) == 36
        assert session.scalar(select(func.count()).select_from(Outbox)) == 0
    path = serving.prepared_dir / "interactions.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="different offline data"):
        seed_database(serving.prepared_dir, serving.database_url)
    engine.dispose()


def test_corrupt_artifacts_fail_readiness(serving):
    weights = serving.artifact_dir / "cross" / "weights.npz"
    weights.write_bytes(weights.read_bytes() + b" ")
    with TestClient(create_app(serving)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/models").status_code == 503


def test_evaluations_follow_loaded_freeze_and_keep_device(serving):
    directory = serving.artifact_dir
    freeze = directory / "freeze.json"
    test = directory / "test.json"
    with TestClient(create_app(serving)) as client:
        row = {"model": "popular", "inference_device": "cpu"}
        report = {"freeze_sha256": digest_file(freeze), "results": [row]}
        test.write_text(json.dumps(report))
        assert client.get("/evaluations").json() == {**report, "phase": "test"}
        freeze.write_text(json.dumps({**json.loads(freeze.read_text()), "seed": 77}))
        test.write_text(json.dumps({**report, "freeze_sha256": digest_file(freeze)}))
        assert client.get("/evaluations").status_code == 503
        test.write_text("invalid json")
        assert client.get("/evaluations").status_code == 503
        assert client.get("/ready").is_success
