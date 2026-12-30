# SafeAge reproducibility

This repository accompanies *SafeAge: Context-Sensitive Safety Classification for Bangla LLMs and Agentic Systems across Four Language Forms*. It provides saved numeric predictions and analysis code for the revised evaluation.

## Verify the reported results

Use Python 3.11 or newer. The script checks the archived evaluation using saved predictions. Model training and inference require separate environments.

```sh
python -m pip install -r requirements.txt
python verify.py
```

Supply `--data-dir /path/to/SafeAge_v3` to verify the checksums of the six original dataset inputs as well. The test metadata here contains record and group IDs, reference labels, language, and translation flags. Predictions contain only IDs, scores, and decisions.

| Paper results | Files in `evidence/` |
| --- | --- |
| Tables IV and VI, pooled results and results by language | `primary_predictions.csv`, `primary_config.json`, `primary_trained_results.csv`, `frozen_results.csv`, and the two `*_by_language.csv` tables |
| Section V-A, paired trained-model comparisons | `primary_paired_differences.csv` |
| Table V, three training runs per neural model | `repeat_predictions.csv`, `repeat_results.csv`, `repeat_summary.csv` |
| Sections V-B–D, translation, case consistency, and context contrasts | `translation_slices.csv`, `case_consistency.csv`, `context_pairs.csv` |
| Table VII, fixed-checkpoint truncation | `truncation_*_predictions.csv`, `truncation_metrics.csv`, `truncation_paired_differences.csv`, `truncation_prediction_checks.csv` |
| Section III-C, human audit | `audit_counts.json` and the protocol below |

## Human audit

The original two authors labeled disjoint subsets. In the follow-up, two auditors separately reviewed all four forms and their supplied context for each test case under the same allow/block policy. The released labels and the other auditor’s judgments stayed hidden until both first passes were complete. Each auditor recorded one decision per case. They agreed on all 301 test cases, comprising 189 allows and 112 blocks, with unweighted Cohen’s κ = 1.00. Both matched the released labels. Reason codes differed on 21 cases. The agreement concerns case-level decisions. Language-form equivalence and naturalness require a separate assessment.

## Dataset and seed-42 checkpoints

- [SafeAge dataset on Zenodo](https://doi.org/10.5281/zenodo.23622437). The experiment inputs are called SafeAge v3. The Zenodo version DOI identifies deposit version v1. The record lists CC BY 4.0. The licenses of the legacy source examples are undocumented.
- [SafeAge Guard, pinned release](https://huggingface.co/mehedi4/SafeAge-Guard/tree/d2925887c9276c9e64af4f2b2e55aadf9a0c7526)
- [SafeAge-adapted TigerLLM, pinned release](https://huggingface.co/mehedi4/SafeAge-TigerLLM-1B/tree/aa05a324800a3d2d6ba680f8f719986f04c782b7)
- [SafeAge XLM-R, pinned release](https://huggingface.co/mehedi4/SafeAge-XLM-R-Base/tree/3fb84d78a184caeb224072dcefed3b8c3c5fab9d)

The seed-42 checkpoints are the original fitted models. The repeat-run CSV records include thresholds, selected epochs, and software versions. The aggregate audit evidence supports recalculation of agreement from its decision counts.
