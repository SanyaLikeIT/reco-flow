"""Explicit tensor/array artifacts; no executable object pickles."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from recoflow.models.classical import ALS, ItemKNN, Popular
from recoflow.models.sequential import NeuralRecommender, SequentialTransformer


def save_model(model, directory: Path, metadata: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if isinstance(model, Popular):
        np.savez_compressed(directory / "weights.npz", popularity=model.popularity)
    elif isinstance(model, ItemKNN):
        sparse.save_npz(directory / "similarity.npz", model.similarity)
        np.savez_compressed(directory / "weights.npz", popularity=model.popularity)
    elif isinstance(model, ALS):
        np.savez_compressed(directory / "weights.npz", items=model.items)
    else:
        torch.save(model.network.state_dict(), directory / "weights.pt")


def load_model(directory: Path, device: str = "cpu"):
    metadata = json.loads((directory / "model.json").read_text())
    name = metadata["model"]
    if name in {"popular", "itemknn", "als"}:
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
            if name == "popular":
                model = Popular()
                model.popularity = arrays["popularity"].copy()
            elif name == "itemknn":
                model = ItemKNN()
                model.similarity = sparse.load_npz(directory / "similarity.npz")
                model.popularity = arrays["popularity"].copy()
            else:
                model = ALS(**metadata["parameters"])
                model.items = arrays["items"].copy()
        return model
    network = SequentialTransformer(**metadata["parameters"])
    network.load_state_dict(
        torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    )
    return NeuralRecommender(network, device=device)
