"""The model and training of examples/names.fn in plain Python, on scalars as
Andrej Karpathy's microgpt has it. Prints the loss every 100 steps.

    python3 benchmarks/names.py < names.txt
"""

import math
import random
import sys


class Value:
    __slots__ = ("number", "slope", "sources", "slopes")

    def __init__(self, number, sources=(), slopes=()):
        self.number, self.slope, self.sources, self.slopes = number, 0, sources, slopes

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.number + other.number, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.number * other.number, (self, other), (other.number, self.number))

    def __pow__(self, power):
        return Value(self.number**power, (self,), (power * self.number ** (power - 1),))

    def log(self):
        return Value(math.log(self.number), (self,), (1 / self.number,))

    def exp(self):
        return Value(math.exp(self.number), (self,), (math.exp(self.number),))

    def relu(self):
        return Value(max(0, self.number), (self,), (float(self.number > 0),))

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other

    def __truediv__(self, other):
        return self * other**-1

    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        order, seen = [], set()

        def visit(value):
            if value not in seen:
                seen.add(value)
                for source in value.sources:
                    visit(source)
                order.append(value)

        visit(self)
        self.slope = 1
        for value in reversed(order):
            for source, slope in zip(value.sources, value.slopes):
                source.slope += slope * value.slope


WIDTH, HEADS, LONGEST, MARK, STEPS = 16, 4, 16, 26, 1000
SIZE = WIDTH // HEADS
chance = random.Random(42)


def matrix(rows, columns):
    return [[Value(chance.gauss(0, 0.08)) for _ in range(columns)] for _ in range(rows)]


letters, scores, positions = matrix(MARK + 1, WIDTH), matrix(MARK + 1, WIDTH), matrix(LONGEST, WIDTH)
queries, keys, values, joined = (matrix(WIDTH, WIDTH) for _ in range(4))
widened, narrowed = matrix(4 * WIDTH, WIDTH), matrix(WIDTH, 4 * WIDTH)
model = [letters, scores, positions, queries, keys, values, joined, widened, narrowed]
parameters = [value for part in model for row in part for value in row]


def dot(xs, ys):
    return sum(x * y for x, y in zip(xs, ys))


def times(xs, rows):
    return [dot(row, xs) for row in rows]


def plus(xs, ys):
    return [x + y for x, y in zip(xs, ys)]


def softmax(xs):
    highest = max(x.number for x in xs)
    powers = [(x + -highest).exp() for x in xs]
    total = sum(powers)
    return [power / total for power in powers]


def normalized(xs):
    factor = (dot(xs, xs) * (1 / len(xs)) + 1e-5) ** -0.5
    return [x * factor for x in xs]


def next_letter(memory, position, letter):
    x = normalized(plus(letters[letter], positions[position]))
    read = normalized(x)
    query = times(read, queries)
    memory.append((times(read, keys), times(read, values)))
    attended = []
    for start in range(0, WIDTH, SIZE):
        part = slice(start, start + SIZE)
        weights = softmax([dot(query[part], key[part]) * 0.5 for key, _ in memory])
        attended += [dot(weights, [value[column] for _, value in memory]) for column in range(WIDTH)[part]]
    x = plus(x, times(attended, joined))
    thought = [value.relu() for value in times(normalized(x), widened)]
    return times(plus(x, times(thought, narrowed)), scores)


names = [[ord(letter) - ord("a") for letter in line.strip()] for line in sys.stdin]
means, squares = [0.0] * len(parameters), [0.0] * len(parameters)
for step in range(STEPS):
    name = names[step * 7919 % len(names)]
    memory, losses = [], []
    for position, (letter, target) in enumerate(zip([MARK, *name], [*name, MARK][:LONGEST])):
        losses.append(-softmax(next_letter(memory, position, letter))[target].log())
    loss = sum(losses) * (1 / len(losses))
    loss.backward()
    if step % 100 == 0:
        print(f"step {step}: loss {loss.number:.3f}", flush=True)
    rate = 0.01 * (1 - step / STEPS)
    for index, value in enumerate(parameters):
        means[index] = 0.85 * means[index] + 0.15 * value.slope
        squares[index] = 0.99 * squares[index] + 0.01 * value.slope**2
        direction = means[index] / (1 - 0.85 ** (step + 1))
        size = (squares[index] / (1 - 0.99 ** (step + 1))) ** 0.5
        value.number -= rate * direction / (size + 1e-8)
        value.slope = 0
