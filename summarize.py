"""Build the scored summary from the public puzzle rows using only Python."""

import csv
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["style"]), []).append(r)
    for (model, style), group in groups.items():
        solved = [r for r in group if r["solved"] == "True"]
        yield {
            "model": model,
            "style": style,
            "boards": len(group),
            "solved": len(solved),
            "loops": sum(r["same_pair_all_four"] == "True" for r in group),
            "boards_with_reversal": sum(int(r["reversals"]) > 0 for r in group),
            "swaps": sum(int(r["swaps"]) for r in group),
            "responses": sum(int(r["responses"]) for r in group),
            "median_seconds": round(median(float(r["seconds"]) for r in group), 3),
            "median_solved_seconds": round(
                median(float(r["seconds"]) for r in solved), 3
            )
            if solved
            else "",
            **{
                f"median_{key}": median(int(r[key]) for r in group)
                for key in ("input_tokens", "output_tokens", "peak_context")
            },
            **{
                f"solved_min_{cost}": sum(int(r["minimum"]) == cost for r in solved)
                for cost in (1, 2, 3)
            },
        }


if __name__ == "__main__":
    summary = list(summarize(load("puzzles.csv")))
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
