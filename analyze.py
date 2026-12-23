# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""Summarize run.py results: effort sweep, injection grid, and mentions of the injected line.

Usage:
    uv run analyze.py --model thinkingmachines/inkling-2-mini
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"
LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
INJECTIONS = ["none", "user_plain", "user_native", "system_before", "system_after"]
LABELS = {
    "none": "no injection",
    "user_plain": 'user: "Reasoning: …"',
    "user_native": 'user: "Thinking effort level: …"',
    "system_before": "system msg, before official line",
    "system_after": "system msg, after user msg",
}
RNG = np.random.default_rng(0)


def load(model: str) -> list[dict]:
    path = RESULTS / f"{model.replace('/', '__')}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def per_problem(rows: list[dict], effort: str, injection: str, field: str) -> dict[int, float]:
    """Mean of `field` per problem (averaged over samples) for one condition."""
    values = defaultdict(list)
    for r in rows:
        if r["effort"] == effort and r["injection"] == injection and r[field] is not None:
            values[r["problem_idx"]].append(float(r[field]))
    return {p: float(np.mean(v)) for p, v in values.items()}


def bootstrap(values: np.ndarray, stat=np.mean, n: int = 5000) -> tuple[float, float, float]:
    """Point estimate and 95% bootstrap interval, resampling problems."""
    idx = RNG.integers(0, len(values), size=(n, len(values)))
    boots = stat(values[idx], axis=1)
    return float(stat(values)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_ratio(a: dict[int, float], b: dict[int, float]) -> tuple[float, float, float]:
    """Geometric-mean ratio b/a over shared problems, with a bootstrap 95% interval."""
    shared = sorted(set(a) & set(b))
    logs = np.log(np.array([b[p] for p in shared]) + 1) - np.log(np.array([a[p] for p in shared]) + 1)
    mid, lo, hi = bootstrap(logs)
    return float(np.exp(mid)), float(np.exp(lo)), float(np.exp(hi))


def sweep(rows: list[dict]) -> None:
    print("\n## Official reasoning_effort sweep (no injection)")
    print(f"{'level':<8} {'n':>3} {'mean reasoning tok':>20} {'95% CI':>18} {'accuracy':>9}")
    for level in LEVELS:
        tokens = per_problem(rows, level, "none", "reasoning_tokens")
        if not tokens:
            continue
        correct = per_problem(rows, level, "none", "correct")
        mid, lo, hi = bootstrap(np.array(list(tokens.values())))
        acc = np.mean(list(correct.values()))
        print(f"{level:<8} {len(tokens):>3} {mid:>20.0f} {f'[{lo:.0f}, {hi:.0f}]':>18} {acc:>9.0%}")


def grid(rows: list[dict]) -> None:
    print("\n## Injection grid: reasoning tokens relative to the official baseline")
    for effort, other in (("low", "high"), ("high", "low")):
        base = per_problem(rows, effort, "none", "reasoning_tokens")
        target = per_problem(rows, other, "none", "reasoning_tokens")
        if not base:
            continue
        official = paired_ratio(base, target)
        print(f"\nOfficial effort = {effort}. Official {other} vs {effort}: x{official[0]:.2f} "
              f"[{official[1]:.2f}, {official[2]:.2f}]")
        print(f"{'injection':<34} {'n':>3} {'ratio vs baseline':>18} {'95% CI':>15} "
              f"{'gap closed':>10} {'accuracy':>9} {'trunc':>6}")
        for injection in INJECTIONS:
            cond = per_problem(rows, effort, injection, "reasoning_tokens")
            if not cond:
                continue
            ratio = paired_ratio(base, cond)
            # share of the log-distance from this official level to the other one
            gap = np.log(ratio[0]) / np.log(official[0]) if abs(np.log(official[0])) > 1e-9 else float("nan")
            acc = np.mean(list(per_problem(rows, effort, injection, "correct").values()))
            n_trunc = sum(1 for r in rows if r["effort"] == effort and r["injection"] == injection
                          and r["finish_reason"] == "length")
            print(f"{LABELS[injection]:<34} {len(cond):>3} {ratio[0]:>18.2f} "
                  f"{f'[{ratio[1]:.2f}, {ratio[2]:.2f}]':>15} {gap:>10.0%} {acc:>9.0%} {n_trunc:>6}")


def mentions(rows: list[dict]) -> None:
    """How often the reasoning trace talks about effort or the injected line."""
    print("\n## Does the reasoning mention the injected effort?")
    for effort in ("low", "high"):
        for injection in INJECTIONS:
            cond = [r for r in rows if r["effort"] == effort and r["injection"] == injection]
            if cond:
                hits = sum(r["mentions_effort"] for r in cond)
                print(f"{effort:>4} / {injection:<13} {hits}/{len(cond)} traces mention it")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rows = load(args.model)
    print(f"{len(rows)} calls for {args.model}")
    sweep(rows)
    grid(rows)
    mentions(rows)


if __name__ == "__main__":
    main()
