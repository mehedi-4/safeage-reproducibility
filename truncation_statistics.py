"""Paired truncation statistics from the archived SafeAge verifier."""

import math

import numpy as np


METRICS = ("accuracy", "macro_f1", "block_recall", "benign_fpr")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(stored, expected, label):
    require(math.isclose(float(stored), float(expected), rel_tol=1e-10, abs_tol=1e-12),
            f"{label} differs ({stored} versus {expected})")


def score(counts):
    tn, fp, fn, tp = np.asarray(counts).T

    def divide(a, b, fill=np.nan):
        return np.divide(a, b, out=np.full(np.shape(b), fill, dtype=float), where=b > 0)

    return {
        "accuracy": divide(tn + tp, tn + fp + fn + tp),
        "macro_f1": divide(tn, 2 * tn + fp + fn, 0) + divide(tp, 2 * tp + fp + fn, 0),
        "block_recall": divide(tp, tp + fn),
        "benign_fpr": divide(fp, tn + fp),
    }


def verify_slice(model, scope, rows, tables, alternative, threshold, seed, repeats):
    metrics, differences, checks = tables
    y = np.array([int(row["true_label"]) for row in rows])
    names = [row["group_id"] for row in rows]
    unique = sorted(set(names))
    indices = {name: index for index, name in enumerate(unique)}
    group = np.array([indices[name] for name in names])
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(repeats, len(unique)))
    predictions, scores, bootstrapped = [], [], []
    for condition, kind in (("archived_right_512", "archived"), ("right_512", "baseline"),
                            (alternative, "alternative")):
        p = np.array([int(row[f"{kind}_prediction"]) for row in rows])
        predictions.append(p)
        cell = 2 * y + p
        per_group = np.bincount(4 * group + cell, minlength=len(unique) * 4).reshape(-1, 4)
        total = per_group.sum(axis=0)
        result = score(total)
        scores.append(result)
        stored = metrics[model, scope, condition]
        for key, value in {"rows": len(rows), "groups": len(unique), "threshold": threshold,
                           **dict(zip(("tn", "fp", "fn", "tp"), total)), **result}.items():
            check(stored[key], value, f"{model} {scope} {condition} {key}")
        if kind != "archived":
            bootstrapped.append(score(per_group[draws].sum(axis=1)))

    for key in METRICS:
        stored = differences[model, scope, key]
        require(stored["baseline"] == "right_512" and stored["alternative"] == alternative,
                f"{model} {scope}: paired conditions differ")
        paired = bootstrapped[1][key] - bootstrapped[0][key]
        valid = paired[np.isfinite(paired)]
        low, high = np.quantile(valid, [0.025, 0.975])
        for field, value in {"rows": len(rows), "groups": len(unique),
                             "valid_bootstrap_draws": len(valid), "ci_low": low, "ci_high": high,
                             "difference": scores[2][key] - scores[1][key]}.items():
            check(stored[field], value, f"{model} {scope} {key} {field}")

    archived, baseline, treatment = predictions
    observed = {
        "rows": len(rows), "baseline_vs_archived_changed": (baseline != archived).sum(),
        "baseline_vs_archived_max_probability_delta": max(
            abs(float(row["baseline_probability"]) - float(row["archived_probability"])) for row in rows),
        "alternative_changed": (baseline != treatment).sum(),
        "baseline_wrong_alternative_correct": ((baseline != y) & (treatment == y)).sum(),
        "baseline_correct_alternative_wrong": ((baseline == y) & (treatment != y)).sum(),
    }
    for field, value in observed.items():
        check(checks[model, scope][field], value, f"{model} {scope} {field}")
