from functools import cache

from examples.accuracy import CALIBRATION, EVALUATION, embed, evaluate, populate, summary
from rmd import SQLiteIndex


THRESHOLDS = (0, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1)
COVERAGES = (0, 0.25, 0.5, 0.75, 1)


def calibrate(index, encode):
    def objective(threshold):
        scores, _ = evaluate(index, CALIBRATION, encode, threshold, semantic_only=True)
        return scores.first / scores.count - scores.false_positives / scores.unanswerable

    baseline = max(THRESHOLDS, key=objective)
    floor, _ = evaluate(index, CALIBRATION, encode, baseline, references=True)
    choices = []
    for threshold in THRESHOLDS:
        for coverage in COVERAGES:
            scores, _ = evaluate(index, CALIBRATION, encode, threshold, references=True, coverage=coverage)
            if scores.first >= floor.first and scores.recall >= floor.recall:
                choices.append((scores.false_positives, -scores.first, -scores.recall, threshold, coverage))
    _, _, _, threshold, coverage = min(choices)
    return baseline, threshold, coverage


def report(encode=embed):
    cached = cache(encode)
    with SQLiteIndex(":memory:") as index:
        for corpus in CALIBRATION:
            populate(index, corpus, cached)
        baseline, threshold, coverage = calibrate(index, cached)
        for corpus in EVALUATION:
            populate(index, corpus, cached)
        runs = (
            ("Hybrid with semantic calibration", baseline, {}),
            ("Require references", baseline, dict(references=True)),
            ("Full lexical coverage", baseline, dict(references=True, coverage=1)),
            ("Hybrid calibration", threshold, dict(references=True, coverage=coverage)),
            ("Rerank by overlap", threshold, dict(references=True, coverage=coverage, rerank=True)),
        )
        lines = []
        for label, cutoff, options in runs:
            results = evaluate(index, EVALUATION, cached, cutoff, **options)
            lines.append(f"{label} (cosine {cutoff:g}, coverage {options.get('coverage', 0):g})\n"
                         + summary(*results))
        return "\n\n".join(lines)


if __name__ == "__main__":
    print(report())
