"""Small descriptive reliability and selective-risk metrics for class scores."""

import numpy as np


def _validate_inputs(probabilities, labels, class_names=None):
    scores = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] < 2:
        raise ValueError("probabilities must be a non-empty N-by-K matrix with K >= 2")
    if targets.shape != (scores.shape[0],):
        raise ValueError("labels must contain one class index per probability row")
    if not np.issubdtype(targets.dtype, np.integer):
        if not np.isfinite(targets).all() or not np.equal(targets, np.floor(targets)).all():
            raise ValueError("labels must be integer class indices")
        targets = targets.astype(np.int64)
    else:
        targets = targets.astype(np.int64, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError("probabilities must be finite")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("each probability row must sum to one")
    if targets.min() < 0 or targets.max() >= scores.shape[1]:
        raise ValueError("labels fall outside the probability class range")
    if class_names is None:
        names = [str(index) for index in range(scores.shape[1])]
    else:
        names = list(class_names)
        if len(names) != scores.shape[1]:
            raise ValueError("class_names must match probability columns")
    return scores, targets, names


def aggregate_by_group(probabilities, labels, groups, class_names=None):
    """Average image score vectors to one row per group; require one label/group."""
    scores, targets, _ = _validate_inputs(probabilities, labels, class_names)
    group_values = np.asarray(groups, dtype=object)
    if group_values.shape != (len(targets),):
        raise ValueError("groups must contain one non-empty identifier per row")
    order = []
    members = {}
    for index, value in enumerate(group_values):
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError("group identifiers must be present")
        key = value.item() if isinstance(value, np.generic) else value
        if key not in members:
            order.append(key)
            members[key] = []
        members[key].append(index)
    group_scores = []
    group_labels = []
    for key in order:
        rows = members[key]
        unique_labels = np.unique(targets[rows])
        if len(unique_labels) != 1:
            raise ValueError("a group has conflicting reference labels")
        group_scores.append(scores[rows].mean(axis=0))
        group_labels.append(unique_labels[0])
    return np.asarray(group_scores), np.asarray(group_labels, dtype=np.int64), order


def _equal_width_bins(values, outcomes, n_bins):
    indices = np.minimum((values * n_bins).astype(np.int64), n_bins - 1)
    bins = []
    weighted_gap = 0.0
    total = len(values)
    for bin_index in range(n_bins):
        mask = indices == bin_index
        count = int(mask.sum())
        if count:
            mean_score = float(values[mask].mean())
            observed_rate = float(outcomes[mask].mean())
            gap = abs(mean_score - observed_rate)
            weighted_gap += count / total * gap
        else:
            mean_score = None
            observed_rate = None
            gap = None
        bins.append({
            "lower": bin_index / n_bins,
            "upper": (bin_index + 1) / n_bins,
            "count": count,
            "mean_score": mean_score,
            "observed_rate": observed_rate,
            "absolute_gap": gap,
        })
    return float(weighted_gap), bins


def evaluate_reliability(probabilities, labels, class_names=None, n_bins=10, groups=None):
    """Compute uncalibrated multiclass scores, fixed-bin reliability and class metrics.

    Without groups, each row is the analysis unit. With pseudonymous group IDs,
    image probabilities are averaged within group before metrics are computed.
    No confidence intervals are implied by this function.
    """
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer fixed before analysis")
    scores, targets, names = _validate_inputs(probabilities, labels, class_names)
    unit = "row"
    number_of_groups = None
    if groups is not None:
        scores, targets, ordered_groups = aggregate_by_group(scores, targets, groups, names)
        unit = "group"
        number_of_groups = len(ordered_groups)

    count, class_count = scores.shape
    predictions = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    correct = predictions == targets
    support = np.bincount(targets, minlength=class_count)
    predicted_count = np.bincount(predictions, minlength=class_count)
    true_probabilities = scores[np.arange(count), targets]
    nll = float(-np.log(np.clip(true_probabilities, np.finfo(np.float64).tiny, 1.0)).mean())
    one_hot = np.eye(class_count, dtype=np.float64)[targets]
    brier = float(np.square(scores - one_hot).sum(axis=1).mean())

    per_class = []
    recalls = []
    f1_values = []
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for truth, prediction in zip(targets, predictions):
        confusion[truth, prediction] += 1
    for class_index, name in enumerate(names):
        tp = int(confusion[class_index, class_index])
        class_support = int(support[class_index])
        predicted = int(predicted_count[class_index])
        precision = tp / predicted if predicted else None
        recall = tp / class_support if class_support else None
        f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else (0.0 if class_support and predicted == 0 else None)
        if recall is not None:
            recalls.append(recall)
        if f1 is not None:
            f1_values.append(f1)
        per_class.append({
            "class_index": class_index,
            "class_name": name,
            "support": class_support,
            "predicted_count": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "estimable": class_support > 0,
        })
    missing_classes = [names[index] for index, value in enumerate(support) if value == 0]
    macro_f1 = float(np.mean(f1_values)) if not missing_classes and len(f1_values) == class_count else None
    balanced_accuracy = float(np.mean(recalls)) if not missing_classes and len(recalls) == class_count else None
    top_ece, top_bins = _equal_width_bins(confidence, correct.astype(np.float64), n_bins)
    classwise = []
    for class_index, name in enumerate(names):
        if support[class_index] == 0:
            classwise.append({"class_name": name, "support": 0, "ece": None, "bins": []})
            continue
        ece, bins = _equal_width_bins(scores[:, class_index], (targets == class_index).astype(np.float64), n_bins)
        classwise.append({"class_name": name, "support": int(support[class_index]), "ece": ece, "bins": bins})
    return {
        "unit": unit,
        "n_observations": int(count),
        "n_groups": number_of_groups,
        "n_classes": int(class_count),
        "class_names": names,
        "class_support": {name: int(support[index]) for index, name in enumerate(names)},
        "missing_classes": missing_classes,
        "accuracy": float(correct.mean()),
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
        "nll": nll,
        "brier_multiclass": brier,
        "zero_true_probability_count": int((true_probabilities == 0).sum()),
        "n_bins": n_bins,
        "top_label_ece": top_ece,
        "top_label_reliability_bins": top_bins,
        "classwise": classwise,
        "uncertainty_intervals": None,
        "interval_note": "No interval is computed; choose a resampling unit that matches the independent patient/group design.",
    }


def selective_risk_coverage(probabilities, labels, thresholds, class_names=None, groups=None):
    """Describe retained/deferred errors at a predeclared confidence grid.

    This function reports software metrics only. Thresholds must be declared by
    the caller; it does not select or recommend a threshold.
    """
    scores, targets, names = _validate_inputs(probabilities, labels, class_names)
    if groups is not None:
        scores, targets, _ = aggregate_by_group(scores, targets, groups, names)
    grid = np.asarray(thresholds, dtype=np.float64)
    if grid.ndim != 1 or len(grid) == 0 or not np.isfinite(grid).all():
        raise ValueError("thresholds must be a non-empty finite vector")
    if (grid < 0).any() or (grid > 1).any() or (np.diff(grid) <= 0).any():
        raise ValueError("thresholds must be strictly increasing in [0, 1]")
    predictions = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    correct = predictions == targets
    curve = []
    for threshold in grid:
        retained = confidence >= threshold
        deferred = ~retained
        retained_count = int(retained.sum())
        deferred_count = int(deferred.sum())
        deferred_class_counts = {
            name: int(np.sum(deferred & (targets == index)))
            for index, name in enumerate(names)
        }
        curve.append({
            "threshold": float(threshold),
            "retained_count": retained_count,
            "coverage": retained_count / len(targets),
            "retained_error_count": int(np.sum(retained & ~correct)),
            "retained_error_rate": float(np.mean(~correct[retained])) if retained_count else None,
            "deferred_count": deferred_count,
            "deferred_error_count": int(np.sum(deferred & ~correct)),
            "deferred_error_rate": float(np.mean(~correct[deferred])) if deferred_count else None,
            "deferred_class_counts": deferred_class_counts,
        })
    return {"unit": "group" if groups is not None else "row", "n_observations": len(targets), "curve": curve}