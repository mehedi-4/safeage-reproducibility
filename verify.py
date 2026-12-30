"""Recompute reported SafeAge results from the published numeric evidence."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from truncation_statistics import check, require, score, verify_slice


EVIDENCE = Path(__file__).resolve().parent / "evidence"
LANGUAGES = ("bn", "bn_en", "banglish", "en")


def read(name):
    with (EVIDENCE / f"{name}.csv").open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def index(name, *keys):
    rows = read(name)
    result = {tuple(row[key] for key in keys): row for row in rows}
    require(len(result) == len(rows), f"Duplicate rows in {name}")
    return result


def verify_metrics(name, rows, reference):
    counts = np.bincount(
        [2 * int(row["label"]) + decision for row, decision in rows], minlength=4
    )
    for key, value in {**score(counts), **dict(zip(("tn", "fp", "fn", "tp"), counts))}.items():
        stored_key = "attack_recall" if key == "block_recall" and "attack_recall" in reference else key
        check(reference[stored_key], value, f"{name} {key}")


def primary(test, config):
    by_model = defaultdict(dict)
    for result in read("primary_predictions"):
        model = result["model"]
        record = result["record_id"]
        require(record not in by_model[model], f"Duplicate {model} prediction for {record}")
        by_model[model][record] = result
    trained = config["thresholds"]
    for model, results in by_model.items():
        rows = [(test[(key,)], int(row["prediction"])) for key, row in results.items()]
        missing = test.keys() - {(key,) for key in results}
        if model == "indicguard":
            require(len(missing) == 3 and all(test[key]["label"] == "0" and
                    test[key]["language"] == "banglish" for key in missing), "IndicGuard coverage")
        else:
            require(not missing, f"Missing {model} predictions")
        if model in trained:
            summary = index("primary_trained_results", "model", "threshold_type")
            details = index("trained_by_language", "model", "language")
            whole = summary[(model, "validation_selected")]
            base = [(test[(key,)], int(float(row["score"]) >= 0.5)) for key, row in results.items()]
            verify_metrics(f"{model} threshold 0.5", base, summary[(model, "default_0_5")])
            check(whole["brier"], mean((float(row["score"]) - int(test[(key,)]["label"])) ** 2
                                       for key, row in results.items()), f"{model} Brier")
        else:
            whole = index("frozen_results", "model", "language")[(model, "all")]
            details = index("frozen_by_language", "model", "language")
        verify_metrics(model, rows, whole)
        for language in LANGUAGES:
            verify_metrics(f"{model} {language}", [(row, p) for row, p in rows if row["language"] == language],
                           details[(model, language)])
    return by_model


def paired_intervals(test, predictions, config):
    groups = sorted({row["group_id"] for row in test.values()})
    group_indices = {group: i for i, group in enumerate(groups)}
    tables = {}
    for model in config["models"]:
        cells = np.zeros((len(groups), 4), dtype=int)
        for record, prediction in predictions[model].items():
            row = test[(record,)]
            cell = 2 * int(row["label"]) + int(prediction["prediction"])
            cells[group_indices[row["group_id"]], cell] += 1
        tables[model] = cells
    rng = np.random.default_rng(config["seed"])
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                            size=config["bootstrap_replicates"])
    macro_f1 = {model: score(draws @ cells)["macro_f1"] for model, cells in tables.items()}
    for reference in read("primary_paired_differences"):
        if reference["metric"] != "macro_f1":
            continue
        a, b = reference["model_a"], reference["model_b"]
        low, high = np.nanquantile(macro_f1[a] - macro_f1[b], [0.025, 0.975])
        check(reference["low"], low, f"{a} vs {b} lower bound")
        check(reference["high"], high, f"{a} vs {b} upper bound")


def repeats(test):
    per_run = index("repeat_results", "model", "seed")
    groups = defaultdict(list)
    for row in read("repeat_predictions"):
        key = (row["model"], row["seed"])
        groups[key].append(row)
    require(groups.keys() == per_run.keys(), "Repeat run coverage")
    collected = defaultdict(list)
    for key, rows in groups.items():
        require(len(rows) == len(test) and {(row["record_id"],) for row in rows} == test.keys(),
                f"Incomplete repeat run {key}")
        threshold = float(per_run[key]["threshold"])
        decisions = [(test[(row["record_id"],)], int(float(row["probability"]) >= threshold)) for row in rows]
        cells = np.bincount([2 * int(row["label"]) + p for row, p in decisions], minlength=4)
        results = score(cells)
        for name in ("accuracy", "macro_f1", "block_recall", "benign_fpr"):
            check(per_run[key][name], results[name], f"{key} {name}")
        collected[key[0]].append(float(results["macro_f1"]))
    summaries = index("repeat_summary", "model", "metric")
    for model, values in collected.items():
        reference = summaries[(model, "macro_f1")]
        check(reference["mean"], mean(values), f"{model} repeat mean")
        check(reference["sample_sd"], stdev(values), f"{model} repeat SD")


def diagnostics(test, predictions):
    reviewed = json.loads((EVIDENCE / "audit_counts.json").read_text())
    a, b, c, d = (reviewed[key] for key in ("both_allow", "first_allow_second_block",
                                           "first_block_second_allow", "both_block"))
    n = a + b + c + d
    observed = (a + d) / n
    chance = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    require(n == reviewed["cases"] == 301 and (observed - chance) / (1 - chance) == 1.0, "Audit agreement")
    case_totals = index("case_consistency", "model")
    for (model,), expected in case_totals.items():
        cases = defaultdict(list)
        for (record,), row in test.items():
            cases[row["case_id"]].append(int(predictions[model][record]["prediction"]) == int(row["label"]))
        observed_counts = Counter(sum(decisions) for decisions in cases.values())
        check(expected["all_four_correct"], observed_counts[4], f"{model} all forms correct")
        check(expected["all_four_wrong"], observed_counts[0], f"{model} all forms wrong")
        check(expected["inconsistent_cases"], sum(observed_counts[i] for i in (1, 2, 3)), f"{model} mixed")
    pairs = read("context_pairs")
    unique_pairs = {(row["attack_case_id"], row["benign_case_id"]) for row in pairs}
    require((len(pairs), len(unique_pairs), len({row["group_id"] for row in pairs})) == (61, 17, 16),
            "Context coverage")
    complete = Counter()
    for (record,), row in test.items():
        complete[row["case_id"]] += int(predictions["qwen"][record]["prediction"]) == int(row["label"])
    require(sum(complete[a] == complete[b] == 4 for a, b in unique_pairs) == 12, "Context outcomes")
    for row in read("translation_slices"):
        subset = [(meta, int(predictions["qwen"][record]["prediction"]))
                  for (record,), meta in test.items()
                  if meta["language"] == row["language_form"] and
                  meta["translation_status"] == row["translation_status"]]
        check(row["rows"], len(subset), "Translation subgroup size")
        verify_metrics("Translation subgroup", subset, row)


def truncation(test, predictions):
    tables = (
        index("truncation_metrics", "model", "scope", "condition"),
        index("truncation_paired_differences", "model", "scope", "metric"),
        index("truncation_prediction_checks", "model", "scope"),
    )
    for model, alternative, threshold in (("qwen", "right_1024", 0.24), ("tiger", "right_1024", 0.08),
                                          ("xlmr", "left_512", 0.99)):
        rows = read(f"truncation_{model}_predictions")
        require(len(rows) == len(test) and {(row["record_id"],) for row in rows} == test.keys(),
                f"{model} truncation coverage")
        for row in rows:
            record = row["record_id"]
            require(row["archived_prediction"] == predictions[model][record]["prediction"] ==
                    row["baseline_prediction"], f"{model} archived decision {record}")
            require(row["true_label"] == test[(record,)]["label"] and
                    row["group_id"] == test[(record,)]["group_id"], f"{model} reference {record}")
        subset = [row for row in rows if int(row["original_token_length"]) > 512]
        verify_slice(model, "full_test", rows, tables, alternative, threshold, 20261024, 10_000)
        verify_slice(model, "originally_truncated", subset, tables, alternative, threshold, 20261024, 10_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Optional local copy of the exact SafeAge v3 dataset")
    options = parser.parse_args()
    if options.data_dir:
        checksums = json.loads((EVIDENCE / "dataset_input_checksums.json").read_text())
        for file, expected in checksums.items():
            with (options.data_dir / file).open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"Dataset file differs: {file}")
    test = index("test_rows", "record_id")
    require(len(test) == 1204, "Test set coverage")
    config = json.loads((EVIDENCE / "primary_config.json").read_text())
    predictions = primary(test, config)
    paired_intervals(test, predictions, config)
    repeats(test)
    diagnostics(test, predictions)
    truncation(test, predictions)
    print("Verified the primary and per-language metrics, trained-model paired F1 intervals, nine runs, "
          "audit agreement, case and context outcomes, translation slices, and 24 truncation intervals.")


if __name__ == "__main__":
    main()
