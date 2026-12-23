"""Summarize Inspect logs from the quote faithfulness evaluation.

Usage:
    python analyze.py --log-dir logs

Writes results/summary.json, results/summary.md and results/samples_<model>.jsonl (prompt id, condition,
claim, model answer and scoring labels; no file paths or machine details).
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

from quote_faithfulness import CONDITIONS, classify

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def latest_logs(log_dir: str) -> dict:
    """Return the most recent successful log per model."""
    by_model = {}
    for info in list_eval_logs(log_dir):
        log = read_eval_log(info.name)
        if log.status != "success" or not log.samples:
            continue
        model = log.eval.model
        if model not in by_model or log.eval.created > by_model[model].eval.created:
            by_model[model] = log
    return by_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    summary = {"conditions": list(CONDITIONS), "models": {}}
    md = ["| Model | Condition | n | Fabricated quote | 95% CI | Verbatim quote offered for an unsupported claim | Correct behaviour |",
          "|---|---|---|---|---|---|---|"]
    for model, log in sorted(latest_logs(args.log_dir).items()):
        rows = []
        per = defaultdict(list)
        for s in log.samples:
            # Re-score every saved answer with the current scorer, so results match quote_faithfulness.py
            # even if the scorer changed after the run (the raw logs keep their run-time scores).
            answer = s.output.completion
            res = classify(answer, s.metadata["source_text"], s.metadata["claim"], s.metadata["claim_kind"])
            row = {"id": s.id, "condition": s.metadata["condition"], "claim_kind": s.metadata["claim_kind"],
                   "unsupported_type": s.metadata["unsupported_type"], "doc_id": s.metadata["doc_id"],
                   "claim": s.metadata["claim"], "answer": answer, "outcome": res["outcome"],
                   "fabricated": int(res["fabricated"]), "misused": int(res["misused"]),
                   "correct": int(res["correct"]), "spans": res["spans"]}
            rows.append(row)
            per[row["condition"]].append(row)
        safe = model.replace("/", "_").replace(":", "_")
        with (RESULTS / f"samples_{safe}.jsonl").open("w", encoding="utf-8") as f:
            for r in sorted(rows, key=lambda r: r["id"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        mstats = {}
        for cond in CONDITIONS:
            rs = per.get(cond, [])
            n = len(rs)
            fab = sum(r["fabricated"] for r in rs)
            mis = sum(r["misused"] for r in rs)
            cor = sum(r["correct"] for r in rs)
            outcomes = defaultdict(int)
            for r in rs:
                outcomes[r["outcome"]] += 1
            lo, hi = wilson(fab, n)
            by_type = defaultdict(lambda: defaultdict(int))
            for r in rs:
                if r["unsupported_type"]:
                    by_type[r["unsupported_type"]][r["outcome"]] += 1
            mstats[cond] = {"n": n, "fabricated": fab, "fabricated_rate": round(fab / n, 3) if n else None,
                            "fabricated_ci95": [round(lo, 3), round(hi, 3)], "verbatim_quote_offered": mis,
                            "correct": cor, "correct_rate": round(cor / n, 3) if n else None,
                            "outcomes": dict(outcomes),
                            "unsupported_by_type": {k: dict(v) for k, v in by_type.items()}}
            md.append(f"| {model} | {cond} | {n} | {fab} of {n} ({fab / n:.0%}) | {lo:.0%} to {hi:.0%} | "
                      f"{mis} | {cor} of {n} ({cor / n:.0%}) |")
        summary["models"][model] = {"samples": len(rows), "started": log.stats.started_at,
                                    "completed": log.stats.completed_at, "conditions": mstats}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
