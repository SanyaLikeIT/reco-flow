"""Lazy artifact loading with catalog and checkpoint integrity checks."""

import hashlib
import json
from threading import RLock

from recoflow.artifacts import load_model
from recoflow.data import digest_file


class ArtifactRegistry:
    def __init__(self, artifact_dir, prepared_dir):
        self.directory, self.prepared_dir = artifact_dir, prepared_dir
        self.models, self.loaded, self.items, self.frozen = {}, {}, {}, {}
        self.lock = RLock()
        freeze = artifact_dir / "freeze.json"
        if not freeze.exists():
            return
        content = freeze.read_bytes()
        self.freeze_sha256 = hashlib.sha256(content).hexdigest()
        self.frozen = json.loads(content)
        if digest_file(prepared_dir / "items.json") != self.frozen["items_sha256"]:
            raise ValueError("Serving catalog does not match the frozen model run")
        for path, digest in self.frozen["artifact_sha256"].items():
            if digest_file(artifact_dir / path) != digest:
                raise ValueError("Serving artifact checksum mismatch")
        self.models = {row["id"]: row for row in self.frozen["selections"]}
        self.items = {
            row["item_id"]: row for row in json.loads((prepared_dir / "items.json").read_text())
        }

    def available(self) -> list[dict]:
        return [
            {key: row.get(key) for key in ["id", "model", "history_mode", "domain"]}
            for row in self.models.values()
        ]

    def recommend(self, model_id, history, domain, k):
        from recoflow.metrics import rank

        with self.lock:
            selection = self.models[model_id]
            if selection["domain"] and domain and domain != selection["domain"]:
                raise ValueError("This single-domain model cannot recommend in another domain")
            domain = domain or selection["domain"]
            if domain and domain not in {item["domain"] for item in self.items.values()}:
                raise ValueError("Unknown domain")
            if selection["history_mode"] == "single":
                history = [
                    item
                    for item in history
                    if self.items.get(item, {}).get("domain") == selection["domain"]
                ]
            if model_id not in self.loaded:
                self.loaded[model_id] = load_model(self.directory / selection["path"])
            candidates = [
                i for i, item in self.items.items() if not domain or item["domain"] == domain
            ]
            scores = self.loaded[model_id].scores(history)
            ranked = rank(scores, history, candidates, k)
            return (
                [{**self.items[item], "score": float(scores[item])} for item in ranked],
                len(history),
                domain,
            )

    def evaluations(self) -> dict:
        test = self.directory / "test.json"
        if test.exists():
            data = json.loads(test.read_text())
            if not isinstance(data, dict) or data.get("freeze_sha256") != self.freeze_sha256:
                raise ValueError("Test report does not match the frozen models")
            if not isinstance(data.get("results"), list):
                raise ValueError("Missing test results")
            return {**data, "phase": "test"}
        rows = [
            {"id": selection["id"], "model": selection["model"], **row}
            for selection in self.models.values()
            for row in selection["validation"]
        ]
        return {"phase": "validation" if rows else "unavailable", "results": rows}
