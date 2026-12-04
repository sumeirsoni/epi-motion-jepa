"""Compare paired binary planning outcomes using only the standard library."""

import argparse
import json
import math
import random
from pathlib import Path

PANEL_KEYS = (
    "rows",
    "episodes",
    "start_steps",
    "reset_seeds",
    "goal_offset",
    "eval_budget",
    "planner",
)


def compare(left, right, draws=50_000, seed=3072):
    if any(left[key] != right[key] for key in PANEL_KEYS):
        raise ValueError("Evaluation panels or planner settings differ")
    for key in ("action_mean", "action_scale"):
        if key in left and key in right and left[key] != right[key]:
            raise ValueError(f"Action normalization differs: {key}")
    a, b = left["successes"], right["successes"]
    n = len(a)
    if not n or not n == len(b) == len(left["rows"]):
        raise ValueError("Outcome counts do not match the panel")
    if any(type(v) is not bool for v in a + b):
        raise ValueError("Expected Boolean per-start outcomes")
    if draws < 2:
        raise ValueError("At least two bootstrap draws are required")
    gained = sum(x and not y for x, y in zip(a, b))
    lost = sum(y and not x for x, y in zip(a, b))
    discordant = gained + lost
    rng = random.Random(seed)
    differences = [int(x) - int(y) for x, y in zip(a, b)]
    samples = sorted(100 * sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    p_value = min(
        1.0,
        2
        * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
        / 2**discordant,
    )
    return {
        "starts": n,
        "left_successes": sum(a),
        "right_successes": sum(b),
        "left_only": gained,
        "right_only": lost,
        "both_success": sum(a) - gained,
        "both_fail": n - sum(a) - lost,
        "difference_pp": 100 * (gained - lost) / n,
        "paired_start_ci95_pp": [samples[int((draws - 1) * q)] for q in (0.025, 0.975)],
        "exact_mcnemar_p": p_value,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--draws", type=int, default=50_000)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.left.read_text()),
                json.loads(args.right.read_text()),
                args.draws,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
