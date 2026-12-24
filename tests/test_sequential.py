import numpy as np
import pytest
import torch

from recoflow.models.sequential import (
    CausalExamples,
    MaskedExamples,
    NeuralRecommender,
    SequentialTransformer,
    attention_mask,
    pad,
    seed_everything,
)


def network(objective="causal"):
    seed_everything(42)
    return SequentialTransformer(
        8,
        [0, 1, 1, 1, 1, 2, 2, 2, 2],
        objective=objective,
        max_length=6,
        dimension=8,
        heads=2,
        dropout=0,
    )


def test_padding_and_causal_training_targets_exclude_future():
    assert pad([1, 2], 4).tolist() == [1, 2, 0, 0]
    assert pad([1, 2, 3], 2).tolist() == [2, 3]
    examples = CausalExamples([[1, 2, 3]], 4)
    tokens, position, target = examples[0]
    assert tokens.tolist() == [1, 0, 0, 0]
    assert position.item() == 0 and target.item() == 2
    assert attention_mask(3).tolist() == [
        [False, True, True],
        [False, False, True],
        [False, False, False],
    ]


def test_causal_attention_cannot_see_future_and_padding_is_ignored():
    model = network().eval()
    with torch.inference_mode():
        left = model(torch.tensor([[1, 2, 3, 0, 0, 0]]))
        right = model(torch.tensor([[1, 2, 8, 0, 0, 0]]))
        shorter = model(torch.tensor([[1, 2]]))
    torch.testing.assert_close(left[:, :2], right[:, :2])
    torch.testing.assert_close(left[:, :2], shorter)
    assert left.shape == (1, 6, 9)
    with pytest.raises(ValueError, match="non-padding"):
        model(torch.zeros((1, 6), dtype=torch.long))


def test_masked_labels_only_supervise_selected_real_tokens():
    dataset = MaskedExamples([[1, 2, 3]], 6, 9, list(range(1, 9)), probability=0.01, seed=7)
    tokens, labels = dataset[0]
    assert labels.ne(0).sum() >= 1
    assert labels[3:].eq(0).all()
    assert tokens[3:].eq(0).all()
    assert set(labels[labels.ne(0)].tolist()).issubset({1, 2, 3})
    torch.testing.assert_close(dataset[0][0], tokens)


@pytest.mark.parametrize("objective", ["causal", "masked"])
def test_neural_scores_and_both_objectives_backpropagate(objective):
    model = network(objective)
    tokens = torch.tensor([[1, 2, 9 if objective == "masked" else 3, 0, 0, 0]])
    logits = model(tokens, (torch.tensor([0]), torch.tensor([2])))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([4]))
    loss.backward()
    assert model.item_embedding.weight.grad.abs().sum() > 0
    wrapper = NeuralRecommender(model)
    assert wrapper.scores([1, 2]).shape == (9,)
    assert np.isfinite(wrapper.scores([])).all()
