"""Live stack contract: PostgreSQL-backed history must reflect a consumed Kafka event."""

import os
import time

import httpx
import pytest
from confluent_kafka import Producer
from sqlalchemy import select
from sqlalchemy.orm import Session

from recoflow.api.database import Interaction, RejectedEvent, make_engine
from recoflow.api.schemas import InteractionEvent

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("STACK_API_URL"), reason="Set STACK_API_URL for a running Compose stack"
    ),
]


def test_postgres_kafka_round_trip_and_redelivery():
    with httpx.Client(base_url=os.environ["STACK_API_URL"], timeout=10) as client:
        assert client.get("/ready").json()["events_mode"] == "kafka"
        user = client.get("/users").json()[0]
        item = client.get("/items").json()[0]["item_id"]
        value = InteractionEvent(user_id=user, item_id=item).model_dump(mode="json")
        assert client.post("/interactions", json=value).json()["status"] == "queued"
        assert client.post("/interactions", json=value).json()["status"] == "duplicate"
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            history = client.get(f"/users/{user}/history", params={"limit": 1000}).json()
            matching = [row for row in history if row["event_id"] == value["event_id"]]
            if matching:
                assert len(matching) == 1
                assert matching[0]["source"] == "application"
                break
            time.sleep(0.5)
        else:
            pytest.fail("Kafka event did not reach persisted user history within 45 seconds")
        assert client.get("/metrics").json()["outbox_pending"] == 0
    if os.getenv("INTEGRATION_DATABASE_URL"):
        engine = make_engine(os.environ["INTEGRATION_DATABASE_URL"])
        with Session(engine) as session:
            assert (
                session.scalar(
                    select(Interaction.event_id).where(Interaction.event_id == value["event_id"])
                )
                == value["event_id"]
            )
        if os.getenv("INTEGRATION_KAFKA_BOOTSTRAP_SERVERS"):
            producer = Producer(
                {
                    "bootstrap.servers": os.environ["INTEGRATION_KAFKA_BOOTSTRAP_SERVERS"],
                    "message.timeout.ms": 10000,
                }
            )
            positions = []

            def delivery(error, message):
                assert error is None, error
                positions.append(f"{message.topic()}:{message.partition()}:{message.offset()}")

            producer.produce(
                "recoflow.interactions.v1",
                key=user,
                value=InteractionEvent.model_validate(value).model_dump_json(),
                on_delivery=delivery,
            )
            assert producer.flush(15) == 0
            producer.produce(
                "recoflow.interactions.v1",
                key=user,
                value=b'{"schema_version":2}',
                on_delivery=delivery,
            )
            assert producer.flush(15) == 0
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                with Session(engine) as session:
                    rejected = session.get(RejectedEvent, positions[-1])
                    if rejected:
                        assert (
                            len(
                                session.scalars(
                                    select(Interaction).where(
                                        Interaction.event_id == value["event_id"]
                                    )
                                ).all()
                            )
                            == 1
                        )
                        break
                time.sleep(0.5)
            else:
                pytest.fail("Malformed Kafka event was not quarantined after duplicate redelivery")
        engine.dispose()
