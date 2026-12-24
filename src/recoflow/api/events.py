"""Transactional outbox, acknowledged Kafka delivery, and idempotent consumption."""

import logging
import time

from confluent_kafka import Consumer, Producer, TopicPartition
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from recoflow.api.database import (
    Base,
    Interaction,
    Item,
    Outbox,
    Profile,
    RejectedEvent,
    make_engine,
)
from recoflow.api.logging import configure_logging
from recoflow.api.schemas import InteractionEvent
from recoflow.api.settings import Settings

logger = logging.getLogger("recoflow.events")


class EventConflict(ValueError):
    pass


def same_event(row: Interaction, value: InteractionEvent) -> bool:
    return (
        row.user_id == value.user_id
        and row.item_id == value.item_id
        and row.event_type == value.event_type
        and row.occurred_at_ms == int(value.occurred_at.timestamp() * 1000)
    )


def process_event(session: Session, value: InteractionEvent) -> bool:
    """Return False for exact redelivery; reject reuse of an ID with different content."""
    existing = session.get(Interaction, str(value.event_id))
    if existing:
        if not same_event(existing, value):
            raise EventConflict("event_id already belongs to a different interaction")
        return False
    if not session.get(Profile, value.user_id) or not session.get(Item, value.item_id):
        raise ValueError("Unknown profile or item")
    try:
        with session.begin_nested():
            session.add(
                Interaction(
                    event_id=str(value.event_id),
                    user_id=value.user_id,
                    item_id=value.item_id,
                    event_type=value.event_type,
                    occurred_at_ms=int(value.occurred_at.timestamp() * 1000),
                    source="application",
                )
            )
            session.flush()
    except IntegrityError:
        existing = session.get(Interaction, str(value.event_id))
        if existing and same_event(existing, value):
            return False
        raise EventConflict("Concurrent conflicting event") from None
    return True


def enqueue_event(session: Session, value: InteractionEvent) -> bool:
    existing = session.get(Outbox, str(value.event_id))
    payload = value.model_dump(mode="json")
    if existing:
        if InteractionEvent.model_validate(existing.payload) != value:
            raise EventConflict("event_id already queued with different content")
        return False
    try:
        with session.begin_nested():
            session.add(Outbox(event_id=str(value.event_id), payload=payload))
            session.flush()
    except IntegrityError:
        existing = session.get(Outbox, str(value.event_id))
        if existing and InteractionEvent.model_validate(existing.payload) == value:
            return False
        raise EventConflict("Concurrent conflicting outbox event") from None
    return True


def publish_acknowledged(producer, topic: str, payload: dict) -> None:
    acknowledged, errors = [], []

    def delivery(error, _message):
        errors.append(str(error)) if error else acknowledged.append(True)

    producer.produce(
        topic,
        key=payload["user_id"],
        value=InteractionEvent.model_validate(payload).model_dump_json(),
        on_delivery=delivery,
    )
    remaining = producer.flush(10)
    if remaining or errors or not acknowledged:
        raise RuntimeError("Kafka delivery was not acknowledged; outbox remains pending")


def dispatch_outbox(engine, producer, topic: str, limit: int = 100) -> int:
    sent = 0
    with Session(engine) as session, session.begin():
        rows = session.scalars(
            select(Outbox)
            .where(Outbox.published.is_(False))
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()
        for row in rows:
            publish_acknowledged(producer, topic, row.payload)
            row.published = True
            sent += 1
    return sent


def consume():
    configure_logging()
    settings = Settings.from_env()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    producer = Producer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "enable.idempotence": True,
            "message.timeout.ms": 10000,
        }
    )
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": "recoflow-interaction-writer-v1",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "enable.auto.offset.store": False,
        }
    )
    consumer.subscribe([settings.kafka_topic])
    try:
        while True:
            message = None
            try:
                dispatch_outbox(engine, producer, settings.kafka_topic)
                message = consumer.poll(1)
                if message is None:
                    continue
                if message.error():
                    logger.error("kafka_poll_failed", extra={"reason": str(message.error())})
                    continue
                try:
                    value = InteractionEvent.model_validate_json(message.value())
                    with Session(engine) as session, session.begin():
                        process_event(session, value)
                except (ValidationError, ValueError) as error:
                    key = f"{message.topic()}:{message.partition()}:{message.offset()}"
                    with Session(engine) as session, session.begin():
                        if not session.get(RejectedEvent, key):
                            session.add(
                                RejectedEvent(
                                    message_id=key,
                                    reason=str(error)[:1000],
                                    payload=(message.value() or b"").decode(errors="replace")[
                                        :65536
                                    ],
                                )
                            )
                    logger.warning("event_quarantined", extra={"message_id": key})
                consumer.commit(message=message, asynchronous=False)
            except KeyboardInterrupt:
                break
            except Exception:
                logger.exception("event_worker_retry")
                if message is not None and not message.error():
                    consumer.seek(
                        TopicPartition(message.topic(), message.partition(), message.offset())
                    )
                time.sleep(2)
    finally:
        consumer.close()
        producer.flush(5)
        engine.dispose()
