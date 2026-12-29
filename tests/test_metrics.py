import numpy as np

from ccg.metrics import bottom_fraction_labels, decide, evaluate_predictions, mean_average_precision, rare_f1_at


def test_bottom_fraction_selects_floor_p_times_L_least_frequent():
    counts = np.array([100, 5, 50, 1, 5])
    # floor(0.4 * 5) = 2 -> the two least frequent: label 3 (1) and label 1 (5, lower index wins the tie with 4)
    assert bottom_fraction_labels(counts, 0.4).tolist() == [False, True, False, True, False]
    # at least one label even when p * L < 1
    assert bottom_fraction_labels(counts, 0.1).sum() == 1


def test_rare_f1_only_scores_rare_labels():
    counts = np.array([100, 50, 2, 1])
    Y = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    pred = np.array([[0, 1, 1, 0], [1, 0, 0, 1]])   # wrong on both common labels, right on both rare
    assert rare_f1_at(pred, Y, counts, 0.5) == 1.0
    assert rare_f1_at(pred, Y, counts, 1.0) == 0.5


def test_rare_f1_skips_labels_without_positives_or_predictions():
    counts = np.array([10, 1, 2])
    Y = np.array([[1, 0, 1], [1, 0, 0]])
    pred = np.array([[1, 0, 1], [1, 0, 0]])
    # label 1 has no positive and no prediction: undefined, skipped (not counted as 0)
    assert rare_f1_at(pred, Y, counts, 0.67) == 1.0


def test_map_matches_hand_computed_average_precision():
    probs = np.array([[0.9], [0.8], [0.1]])
    Y = np.array([[1], [0], [1]])
    assert abs(mean_average_precision(probs, Y) - (1.0 + 2 / 3) / 2) < 1e-9


def test_decide_single_label_uses_argmax_even_below_threshold():
    probs = np.array([[0.2, 0.3, 0.1], [0.6, 0.7, 0.9]])
    assert decide(probs, single_label=True).tolist() == [[0, 1, 0], [0, 0, 1]]
    assert decide(probs, single_label=False).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_evaluate_predictions_reports_percentages():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    Y = np.array([[1, 0], [0, 1]])
    out = evaluate_predictions(probs, Y, np.array([3, 1]), single_label=True, rare_fractions=(0.5,))
    assert out == {"map": 100.0, "micro_f1": 100.0, "macro_f1": 100.0, "rare_f1@50": 100.0}
