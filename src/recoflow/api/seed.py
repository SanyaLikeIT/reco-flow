"""Idempotently seed train-period profiles and catalog into the operational database."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.orm import Session

from recoflow.api.database import Base, DatasetState, Interaction, Item, Profile, make_engine
from recoflow.api.settings import Settings
from recoflow.data import digest_file, load_prepared


def seed_database(directory: Path, database_url: str | None = None):
    settings = Settings.from_env()
    engine = make_engine(database_url or settings.database_url)
    Base.metadata.create_all(engine)
    frame, items = load_prepared(directory)
    train = frame[frame.split.eq("train")]
    digest = digest_file(directory / "interactions.csv")
    with Session(engine) as session, session.begin():
        previous = session.get(DatasetState, "interactions")
        if previous and previous.digest != digest:
            raise ValueError(
                "This database was seeded with different offline data; use a separate database"
            )
        if not previous:
            session.add(DatasetState(name="interactions", digest=digest))
        for item in items:
            existing = session.get(Item, item["item_id"])
            if existing and (
                existing.parent_asin != item["parent_asin"] or existing.domain != item["domain"]
            ):
                raise ValueError("Operational item IDs do not match the offline catalog")
            if not existing:
                session.add(Item(**item))
        for user in sorted(train.user_id.unique()):
            if not session.get(Profile, user):
                session.add(Profile(user_id=user))
        session.flush()
        for row in train.itertuples(index=False):
            event_id = str(
                uuid5(NAMESPACE_URL, f"amazon-review:{row.user_id}:{row.item_id}:{row.timestamp}")
            )
            if not session.get(Interaction, event_id):
                session.add(
                    Interaction(
                        event_id=event_id,
                        user_id=row.user_id,
                        item_id=int(row.item_id),
                        occurred_at_ms=int(row.timestamp),
                        event_type="review",
                        source="offline_train",
                    )
                )
    engine.dispose()
    print(
        f"Seeded {train.user_id.nunique()} profiles and {len(items)} items using training interactions only"
    )
