"""Checks exp, log and tanh against Python's, on random numbers of many sizes.

    tests/check.py EVALUATE

`EVALUATE` is tests/evaluate.fn, built.
"""

import math
import random
import subprocess
import sys

chance = random.Random(1)


def sized(low, high):
    return chance.choice([-1, 1]) * chance.uniform(1, 10) * 10 ** chance.uniform(low, high)


# For each function, its inputs and how many units in the last place it may be off.
CASES = {
    "exp": (lambda: sized(-10, 1.87), 1),
    "log": (lambda: abs(sized(-300, 300)) if chance.random() < 0.5 else chance.uniform(0.5, 2), 1),
    "tanh": (lambda: sized(-10, 1.5), 2),
}

cases = [(name, x()) for name, (x, _) in CASES.items() for _ in range(20_000)]
lines = "".join(f"{name} {x!r}\n" for name, x in cases)
done = subprocess.run([sys.argv[1]], input=lines, capture_output=True, text=True, check=True)
results = [float(line) for line in done.stdout.splitlines()]
assert len(results) == len(cases), f"{len(results)} results for {len(cases)} lines"

worst = dict.fromkeys(CASES, 0.0)
for (name, x), result in zip(cases, results):
    expected = getattr(math, name)(x)
    worst[name] = max(worst[name], abs(result - expected) / math.ulp(expected))
print(", ".join(f"{name}: at most {units:g} units off" for name, units in worst.items()))
sys.exit(any(worst[name] > allowed for name, (_, allowed) in CASES.items()))
