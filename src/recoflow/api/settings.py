import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///data/app.db"
    artifact_dir: Path = Path("artifacts/dev")
    prepared_dir: Path = Path("data/processed")
    events_mode: str = "sync"
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "recoflow.interactions.v1"

    @classmethod
    def from_env(cls):
        mode = os.getenv("EVENTS_MODE", "sync")
        if mode not in {"sync", "kafka"}:
            raise ValueError("EVENTS_MODE must be sync or kafka")
        return cls(
            database_url=os.getenv("DATABASE_URL", cls.database_url),
            artifact_dir=Path(os.getenv("ARTIFACT_DIR", "artifacts/dev")),
            prepared_dir=Path(os.getenv("PREPARED_DIR", "data/processed")),
            events_mode=mode,
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
            kafka_topic=os.getenv("KAFKA_TOPIC", "recoflow.interactions.v1"),
        )
