"""Compact SASRec-inspired and BERT4Rec-inspired models, not exact reproductions."""

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(2)


def pad(sequence: list[int], length: int) -> torch.Tensor:
    result = torch.zeros(length, dtype=torch.long)
    values = sequence[-length:]
    if values:
        result[: len(values)] = torch.tensor(values)
    return result


def attention_mask(length: int) -> torch.Tensor:
    return torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)


class CausalExamples(Dataset):
    def __init__(self, histories: list[list[int]], max_length: int):
        self.histories, self.max_length = histories, max_length
        self.examples = [
            (u, step) for u, seq in enumerate(histories) for step in range(1, len(seq))
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        user, step = self.examples[index]
        seq = self.histories[user]
        context = seq[max(0, step - self.max_length) : step]
        return (
            pad(context, self.max_length),
            torch.tensor(len(context) - 1),
            torch.tensor(seq[step]),
        )


class MaskedExamples(Dataset):
    """80/10/10 corruption, at least one supervised token, epoch-specific seeded masks."""

    def __init__(self, histories, max_length, mask_id, candidates, probability=0.2, seed=42):
        self.windows = [
            seq[start : start + max_length]
            for seq in histories
            for start in range(0, len(seq), max_length)
            if seq[start : start + max_length]
        ]
        self.max_length, self.mask_id = max_length, mask_id
        self.candidates, self.probability, self.seed, self.epoch = candidates, probability, seed, 0

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        seq = self.windows[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        chosen = rng.random(len(seq)) < self.probability
        if not chosen.any():
            chosen[rng.integers(len(seq))] = True
        tokens = pad(seq, self.max_length)
        labels = torch.zeros(self.max_length, dtype=torch.long)
        for position in np.flatnonzero(chosen):
            labels[position] = tokens[position]
            choice = rng.random()
            if choice < 0.8:
                tokens[position] = self.mask_id
            elif choice < 0.9:
                tokens[position] = int(rng.choice(self.candidates))
        return tokens, labels


class SequentialTransformer(nn.Module):
    def __init__(
        self,
        n_items: int,
        item_domains: list[int],
        objective="causal",
        max_length=32,
        dimension=32,
        heads=2,
        layers=1,
        dropout=0.1,
    ):
        super().__init__()
        self.objective, self.max_length, self.n_items = objective, max_length, n_items
        self.mask_id = n_items + 1
        self.item_embedding = nn.Embedding(n_items + 2, dimension, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, dimension)
        self.domain_embedding = nn.Embedding(max(item_domains) + 1, dimension, padding_idx=0)
        self.register_buffer("item_domains", torch.tensor(item_domains + [0], dtype=torch.long))
        layer = nn.TransformerEncoderLayer(
            dimension,
            heads,
            dimension * 4,
            dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, positions=None) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] > self.max_length:
            raise ValueError("Expected a batch of sequences within max_length")
        padding = tokens.eq(0)
        if padding.all(dim=1).any():
            raise ValueError("Every sequence must contain a non-padding token")
        position_ids = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = (
            self.item_embedding(tokens)
            + self.position_embedding(position_ids)
            + self.domain_embedding(self.item_domains[tokens])
        )
        mask = (
            attention_mask(tokens.shape[1]).to(tokens.device)
            if self.objective == "causal"
            else None
        )
        hidden = self.encoder(self.dropout(hidden), mask=mask, src_key_padding_mask=padding)
        hidden = self.norm(hidden)
        if positions is not None:
            hidden = hidden[positions]
        return hidden @ self.item_embedding.weight[: self.n_items + 1].T


class NeuralRecommender:
    def __init__(self, network: SequentialTransformer, device: str = "cpu"):
        self.network, self.device = network.to(device), device

    @torch.inference_mode()
    def scores(self, history: list[int]) -> np.ndarray:
        self.network.eval()
        if self.network.objective == "masked":
            context = history[-(self.network.max_length - 1) :] + [self.network.mask_id]
        else:
            context = history[-self.network.max_length :]
        if not context:
            return np.zeros(self.network.n_items + 1)
        tokens = pad(context, self.network.max_length).unsqueeze(0).to(self.device)
        return self.network(tokens, (0, len(context) - 1)).float().cpu().numpy()
