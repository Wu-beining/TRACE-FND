import pytest

from trace_fnd.config import load_config
from trace_fnd.utils.metrics import classification_metrics


def test_batch_means_include_short_final_batch():
    cfg = load_config("configs/default.yaml")
    assert cfg.inference.batch_size == 32
    labels = [0, 1] * 108 + [0]
    probs = labels[:192] + [1 - y for y in labels[192:]]
    global_scores = classification_metrics(labels, probs)
    scores = classification_metrics(labels, probs, batch_sizes=[32] * 6 + [25])

    assert scores["accuracy"] == pytest.approx(192 / 217)
    assert scores["batch_mean_accuracy"] == pytest.approx(6 / 7)
    assert scores["batch_mean_macro_f1"] == pytest.approx(6 / 7)
    assert all(scores[key] == value for key, value in global_scores.items())


def test_batch_means_respect_threshold_and_boundaries():
    scores = classification_metrics([1, 0, 1, 0], [0.46, 0.45, 0.45, 0.45], 0.46, batch_sizes=[2, 2])
    assert scores["batch_mean_accuracy"] == scores["accuracy"] == 0.75
    assert scores["batch_mean_macro_f1"] == pytest.approx(2 / 3)
    assert scores["macro_f1"] == pytest.approx(11 / 15)


@pytest.mark.parametrize("sizes", [[], [0, 2], [-1, 3], [1], [3]])
def test_invalid_batch_sizes(sizes):
    with pytest.raises(ValueError, match="Batch sizes"):
        classification_metrics([0, 1], [0.1, 0.8], batch_sizes=sizes)
