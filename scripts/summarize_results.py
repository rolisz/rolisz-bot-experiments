"""Recompute the public tables from anonymous votes and sample metadata (stdlib only)."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize(results_dir: Path) -> dict:
    votes = {name: json.loads((results_dir / f"{name}.json").read_text())["ratings"]
             for name in ("rating_v1", "rating_v2", "rating_v3", "rating_v4_31b")}
    assert set(votes["rating_v1"]) == set(votes["rating_v2"])
    assert set(votes["rating_v3"]) == set(votes["rating_v4_31b"])
    assert set(votes["rating_v3"]) <= set(votes["rating_v1"])
    assert len(votes["rating_v1"]) == 60 and len(votes["rating_v3"]) == 47

    def counts(rows):
        grouped = defaultdict(Counter)
        for row in rows.values():
            for source, value in row.items():
                assert value in {"send", "edit", "no"}
                grouped[source][value] += 1
        return {source: {"n": c.total(), "send": c["send"], "edit": c["edit"], "no": c["no"],
                         "send_percent": 100 * c["send"] / c.total(),
                         "mean_score_out_of_2": (2 * c["send"] + c["edit"]) / c.total()}
                for source, c in sorted(grouped.items())}

    output = {"ratings": {name: counts(rows) for name, rows in votes.items()}}
    output["v1_subset47_old_context"] = counts({k: v for k, v in votes["rating_v1"].items() if k in votes["rating_v3"]})
    output["repeat_agreement"] = {source: sum(row[source] == votes["rating_v2"][key][source]
        for key, row in votes["rating_v1"].items()) for source in ("human", "luna")}
    output["paired"] = {}
    for label, name, first, second in (("batch1_batch8", "rating_v1", "batch1", "batch8"),
        ("human_luna", "rating_v1", "human", "luna"), ("luna_qwen", "rating_v2", "luna", "qwen38")):
        c = Counter((r[first] == "send", r[second] == "send") for r in votes[name].values())
        output["paired"][label] = {"both": c[True, True], "first_only": c[True, False],
                                  "second_only": c[False, True], "neither": c[False, False]}

    cases = json.loads((results_dir / "bestof8.json").read_text())["cases"]
    assert len(cases) == 60 and {c["id"] for c in cases} == set(votes["rating_v1"])
    assert all(len(c["samples"]) == 8 for c in cases)
    bestof = {"perfect_picker": sum(bool(c["sendable_indices"]) for c in cases)}
    bestof["expected_cases_by_k"] = {str(k): sum(1 - (
        math.comb(8 - len(c["sendable_indices"]), k) / math.comb(8, k)
        if 8 - len(c["sendable_indices"]) >= k else 0) for c in cases) for k in range(1, 9)}
    for label in ("sum_logprob", "mean_logprob", "most_repeated_mean_tie", "shortest", "longest"):
        correct = 0
        for case in cases:
            samples = case["samples"]
            occurrences = Counter(s["variant"] for s in samples)
            def score(i):
                s = samples[i]
                average = s["logprob"] / max(1, s["tokens"])
                return {"sum_logprob": s["logprob"], "mean_logprob": average,
                        "most_repeated_mean_tie": (occurrences[s["variant"]], average),
                        "shortest": -s["chars"], "longest": s["chars"]}[label]
            correct += max(range(8), key=score) in case["sendable_indices"]
        bestof[label] = correct
    bestof["sampling"] = {}
    for temp in (0.7, 1.0):
        total = good = with_any = 0
        for case in cases:
            indices = {i for i, s in enumerate(case["samples"]) if s["temperature"] == temp}
            passed = indices & set(case["sendable_indices"])
            total += len(indices)
            good += len(passed)
            with_any += bool(passed)
        bestof["sampling"][str(temp)] = {"n": total, "send": good, "cases_with_any": with_any}
    bestof["cases_with_sendable_over_chars"] = {str(limit): sum(any(
        case["samples"][i]["chars"] > limit for i in case["sendable_indices"]) for case in cases)
        for limit in (15, 30)}
    output["best_of_8"] = bestof
    output["training_runs"] = json.loads((results_dir / "training_runs.json").read_text())
    output["dataset_statistics"] = json.loads((results_dir / "dataset_statistics.json").read_text())
    output["historical_statistics"] = json.loads((results_dir / "experiment_statistics.json").read_text())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--check", action="store_true", help="Verify the committed summary without rewriting it.")
    args = parser.parse_args()
    result = summarize(args.results_dir)
    target = args.results_dir / "summary.json"
    if args.check:
        if json.loads(target.read_text()) != result:
            raise SystemExit("summary.json differs; rerun without --check and inspect the change.")
        print("Public results match the summary.")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n")
        print(target)


if __name__ == "__main__":
    main()
