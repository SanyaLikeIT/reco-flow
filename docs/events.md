# Interaction events and operational data

The application has one HTTP service, one Streamlit client and one small event worker. PostgreSQL stores profiles, catalog metadata, train-history seeds, application events, an outbox and quarantined messages. Offline interactions and model weights stay in separate files. Application events never update evaluation data or silently retrain a model.

## JSON contract

`InteractionEvent` in `src/recoflow/api/schemas.py` is shared by HTTP producers and Kafka consumers. Its generated JSON schema is exported as `interaction-event.schema.json` in this directory.

```json
{
  "schema_version": 1,
  "event_id": "dc570349-1aa7-4712-9fd8-ef003c95eb89",
  "user_id": "user_0000000000000001",
  "item_id": 42,
  "event_type": "view",
  "occurred_at": "2026-01-01T12:00:00Z"
}
```

The values above illustrate the format; use a supported profile and item in requests. Event IDs are UUIDs, timestamps must include a timezone, identifiers must be valid, and unknown fields and events over five minutes in the future are rejected. `view`, `like` and `review` are observed application events, not verified purchases. Clients should retain the same event ID and timestamp when retrying the same event.

## Delivery and failure behavior

In `EVENTS_MODE=kafka`, the API transaction stores an outbox row and returns HTTP 202 (`queued`). A single worker relays unpublished rows using an idempotent Kafka producer. Only acknowledged delivery marks a row published. A crash between broker acknowledgement and the database update can cause redelivery; the event primary key makes processing idempotent. Exact duplicates are ignored; conflicting reuse of an ID is rejected.

The consumer commits offsets only after database persistence. Invalid JSON, incompatible schemas and unknown references are quarantined in `rejected_events` with topic/partition/offset coordinates. They are not inserted into user history. Transient processing failures seek back before retrying; failed worker processes restart in Compose. Delivery is at least once with idempotent database effects, not a claim of Kafka-wide exactly-once processing.

Profiles are seeded only from training-period data, with stable UUIDs for offline review events. Repeated seeding is idempotent. Dataset fingerprints prevent silently mixing incompatible model/catalog mappings in an existing database.

For development without services, `EVENTS_MODE=sync` records the same validated event directly in a local SQLite database. This path does not exercise Kafka or PostgreSQL. The default Compose stack uses PostgreSQL and Kafka; the live integration test checks delivery, duplicate broker messages and quarantine.

Kafka is exposed only on localhost port 19092 for integration tests; containers use `kafka:9092`. PostgreSQL uses localhost port 5432. The application is a local portfolio demonstration; production authentication, TLS, migrations, retention policy and multi-user authorization are outside its scope.
