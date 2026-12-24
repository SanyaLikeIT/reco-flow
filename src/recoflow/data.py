"""Official Amazon Reviews 2023 acquisition and train-only preprocessing."""

import hashlib
import json
import sqlite3
import urllib.request
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd

from recoflow.config import Config

SOURCE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only"
DOMAINS = {"All_Beauty", "Health_and_Personal_Care", "Amazon_Fashion"}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(config: Config) -> list[dict]:
    """Download complete category files atomically, recording content hashes."""
    directory = config.data.raw_dir
    directory.mkdir(parents=True, exist_ok=True)
    manifest = []
    for domain in config.data.domains:
        if domain not in DOMAINS:
            raise ValueError(f"Unsupported domain: {domain}")
        path = directory / f"{domain}.csv.gz"
        url = f"{SOURCE}/{domain}.csv.gz"
        if not path.exists():
            temporary = path.with_suffix(".part")
            try:
                with (
                    urllib.request.urlopen(url, timeout=120) as response,
                    temporary.open("wb") as out,
                ):
                    while block := response.read(1024 * 1024):
                        out.write(block)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        manifest.append(
            {
                "domain": domain,
                "url": url,
                "bytes": path.stat().st_size,
                "sha256": digest_file(path),
            }
        )
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def normalize(chunk: pd.DataFrame, domain: str) -> pd.DataFrame:
    required = {"user_id", "parent_asin", "timestamp", "rating"}
    if not required.issubset(chunk.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(chunk.columns))}")
    frame = chunk[list(sorted(required))].copy()
    for name in ["user_id", "parent_asin"]:
        frame[name] = frame[name].astype("string").str.strip()
    for name in ["timestamp", "rating"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    valid = (
        frame.user_id.notna()
        & frame.parent_asin.notna()
        & frame.user_id.ne("")
        & frame.parent_asin.ne("")
        & frame.timestamp.between(1, 32503680000000)
        & frame.timestamp.mod(1).eq(0)
        & frame.rating.between(1, 5)
    )
    frame = frame.loc[valid].copy()
    frame["timestamp"] = frame.timestamp.astype("int64")
    frame["domain"] = domain
    return frame[["user_id", "parent_asin", "domain", "timestamp", "rating"]]


def stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def boundary_ms(value) -> int:
    utc_value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return int(utc_value.timestamp() * 1000)


def split(frame: pd.DataFrame, train_before: int, test_from: int) -> pd.DataFrame:
    result = frame.sort_values(["timestamp", "user_id", "domain", "parent_asin"]).copy()
    result["split"] = np.where(
        result.timestamp < train_before,
        "train",
        np.where(result.timestamp < test_from, "validation", "test"),
    )
    return result


def prepare(config: Config) -> dict:
    """Stage chunks on disk; sample users using training data only, then read all their rows."""
    cfg = config.data
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stage = cfg.output_dir / "staging.sqlite"
    if stage.exists():
        stage.unlink()
    start, end = boundary_ms(cfg.train_before), boundary_ms(cfg.test_from)
    raw_rows = valid_rows = 0
    with sqlite3.connect(stage) as db:
        db.execute(
            "CREATE TABLE events (user_id TEXT, parent_asin TEXT, domain TEXT, timestamp INTEGER, rating REAL, PRIMARY KEY(user_id,parent_asin,domain))"
        )
        for domain in cfg.domains:
            path = cfg.raw_dir / f"{domain}.csv.gz"
            for chunk in pd.read_csv(
                path, chunksize=cfg.chunk_size, dtype={"user_id": "string", "parent_asin": "string"}
            ):
                raw_rows += len(chunk)
                cleaned = normalize(chunk, domain)
                valid_rows += len(cleaned)
                db.executemany(
                    "INSERT INTO events VALUES (?,?,?,?,?) ON CONFLICT(user_id,parent_asin,domain) DO UPDATE SET rating=CASE WHEN excluded.timestamp<events.timestamp THEN excluded.rating ELSE events.rating END,timestamp=min(events.timestamp,excluded.timestamp)",
                    cleaned.itertuples(index=False, name=None),
                )
                db.commit()
        db.execute("CREATE INDEX event_time ON events(timestamp)")
        counts = db.execute(
            "SELECT domain,COUNT(*),COUNT(DISTINCT user_id),COUNT(DISTINCT parent_asin) FROM events GROUP BY domain"
        ).fetchall()
        overlap = db.execute(
            "SELECT COUNT(*) FROM (SELECT user_id FROM events GROUP BY user_id HAVING COUNT(DISTINCT domain)>1)"
        ).fetchone()[0]
        train_overlap = db.execute(
            "SELECT COUNT(*) FROM (SELECT user_id FROM events WHERE timestamp<? GROUP BY user_id HAVING COUNT(DISTINCT domain)>1)",
            (start,),
        ).fetchone()[0]
        eligible = [
            r[0]
            for r in db.execute(
                "SELECT user_id FROM events WHERE timestamp<? GROUP BY user_id HAVING COUNT(*)>=?",
                (start, cfg.min_user_interactions),
            )
        ]
        chosen = sorted(eligible, key=lambda user: stable_key(user, config.seed))[: cfg.max_users]
        if not chosen:
            raise ValueError("No eligible users before the training cutoff")
        db.execute("CREATE TABLE selected (user_id TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO selected VALUES (?)", [(user,) for user in chosen])
        frame = pd.read_sql_query("SELECT e.* FROM events e JOIN selected s USING(user_id)", db)
    frame = split(frame, start, end)
    selected_rows = len(frame)
    train = frame.loc[frame.split.eq("train")]
    item_counts = train.groupby(["domain", "parent_asin"]).size()
    supported = set(item_counts[item_counts >= cfg.min_item_interactions].index)
    keys = list(zip(frame.domain, frame.parent_asin, strict=True))
    known = np.array([key in supported for key in keys])
    cold = frame.loc[~known].groupby("split").size().to_dict()
    frame = frame.loc[known].copy()
    # Reach a train-only fixed point: removing users must not leave held-out-only vocabulary.
    while True:
        previous_size = len(frame)
        users = frame.loc[frame.split.eq("train")].groupby("user_id").size()
        frame = frame[frame.user_id.isin(users[users >= cfg.min_user_interactions].index)].copy()
        frequencies = frame.loc[frame.split.eq("train")].groupby(["domain", "parent_asin"]).size()
        catalog = set(frequencies[frequencies >= cfg.min_item_interactions].index)
        frame = frame.loc[
            [key in catalog for key in zip(frame.domain, frame.parent_asin, strict=True)]
        ].copy()
        if len(frame) == previous_size:
            break
    if frame.empty:
        raise ValueError(
            "Train-only filtering removed every interaction; lower thresholds or increase max_users"
        )
    training = frame.loc[frame.split.eq("train")]
    item_keys = sorted(set(zip(training.domain, training.parent_asin, strict=True)))
    items = [
        {"item_id": i + 1, "domain": d, "parent_asin": asin, "title": asin}
        for i, (d, asin) in enumerate(item_keys)
    ]
    item_map = {(row["domain"], row["parent_asin"]): row["item_id"] for row in items}
    # Full public user IDs remain only in ignored raw/staging files.
    frame["user_id"] = frame.user_id.map(lambda user: "user_" + stable_key(user, config.seed)[:16])
    frame["item_id"] = [
        item_map[(d, a)] for d, a in zip(frame.domain, frame.parent_asin, strict=True)
    ]
    frame = frame.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)
    frame.to_csv(cfg.output_dir / "interactions.csv", index=False)
    (cfg.output_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n")
    report = {
        "source": "McAuley-Lab/Amazon-Reviews-2023 official deduplicated 0-core pure-ID files",
        "seed": config.seed,
        "train_before_ms": start,
        "test_from_ms": end,
        "raw_rows": raw_rows,
        "invalid_rows": raw_rows - valid_rows,
        "deduplicated_rows": sum(row[1] for row in counts),
        "domains": {d: {"interactions": n, "users": u, "items": i} for d, n, u, i in counts},
        "full_cross_domain_users": overlap,
        "train_cross_domain_users": train_overlap,
        "eligible_train_users": len(eligible),
        "selected_users_before_filtering": len(chosen),
        "selected_complete_history_rows": selected_rows,
        "initial_cold_item_rows": cold,
        "train_only_core_removed_rows": selected_rows - len(frame),
        "retained_users": int(frame.user_id.nunique()),
        "retained_items": len(items),
        "retained_rows": len(frame),
        "split_rows": frame.groupby("split").size().to_dict(),
        "retained_train_cross_domain_users": int(
            (frame[frame.split.eq("train")].groupby("user_id").domain.nunique() > 1).sum()
        ),
        "sampling": "Seeded user hash, eligibility and vocabulary fitted only before train cutoff; all selected histories read before catalog filtering",
        "manifest": json.loads((cfg.raw_dir / "manifest.json").read_text())
        if (cfg.raw_dir / "manifest.json").exists()
        else [],
    }
    (cfg.output_dir / "statistics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_statistics(frame, cfg.output_dir)
    return report


def plot_statistics(frame: pd.DataFrame, directory: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    frame.groupby(["domain", "split"]).size().unstack(fill_value=0).plot.bar(ax=axes[0], rot=20)
    axes[0].set_title("Retained review interactions")
    frame.groupby("user_id").size().plot.hist(ax=axes[1], bins=30, logy=True)
    axes[1].set_title("History lengths")
    frame.assign(
        month=pd.to_datetime(frame.timestamp, unit="ms").dt.to_period("Y").astype(str)
    ).groupby("month").size().plot.bar(ax=axes[2], rot=60)
    axes[2].set_title("Interaction years")
    fig.tight_layout()
    fig.savefig(directory / "exploration.png", dpi=140)
    plt.close(fig)


def load_prepared(directory: Path) -> tuple[pd.DataFrame, list[dict]]:
    return pd.read_csv(directory / "interactions.csv"), json.loads(
        (directory / "items.json").read_text()
    )
