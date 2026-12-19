"""Use the producer's terminal summary as the start condition for SFT."""

import sys
from pathlib import Path

from rft_gate import GOALS, check, load, quotas


def validate(summary, expected):
    tasks = summary["tasks"]
    actual = {(r["suite"], r["task"]): (r["kept"], r["target"], r["pending"]) for r in tasks}
    complete = {key: (n, n, 0) for key, n in expected.items()}
    wanted = sum(expected.values())
    check(summary["accepted"] == summary["soft_target"] == wanted
          and len(tasks) == len(expected) and actual == complete,
          f"RFT_NOT_READY: {summary['accepted']}/{wanted} accepted, or unfinished task quotas")


if __name__ == "__main__":
    summary, targets = map(Path, sys.argv[1:])
    check(summary.is_file(), f"RFT_NOT_READY: producer summary not available at {summary}")
    expected = quotas(targets, GOALS)
    validate(load(summary), expected)
    print(f"RFT_READY accepted={sum(expected.values())} tasks={len(expected)} source={summary.parent}", flush=True)
