# neural

A small neural network library for [Faun](https://github.com/faun-lang/faun), after
Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd). You write a
loss with ordinary arithmetic, and `gradient` returns the loss and its slope with
respect to each parameter. The library also has multilayer networks, softmax, cross
entropy and the Adam optimizer.

This trains a network to compute exclusive or:

```ruby
import neural {Adam, Network, Value, gradient}

# Whether exactly one of two inputs is 1.
examples : List((List(F64), F64))
examples = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]

network : Network
network = Network({sizes: [2, 8, 1], activation: Tanh})

# The sum of the squared errors.
loss : List(Value) -> Value
loss(parameters) -> examples
  .map(|(inputs, wanted)| (
    outputs = network.outputs(parameters, inputs.map(Value.of_f64))
    error = outputs.sum() - Value.of_f64(wanted)
    error * error
  ))
  .sum()

trained : List(F64)
trained = List
  .range(200)
  .fold(Adam.of_parameters(network.random_parameters(1)), |adam, _|
    adam.step(gradient(adam.parameters(), loss).gradient, 0.05))
  .parameters()

expect examples.all(|(inputs, wanted)|
  (network.predict(trained, inputs).sum() - wanted).abs() < 0.1)
```

[`examples/moons.fn`](examples/moons.fn) is micrograd's demo. It separates two
interleaved half circles of points and draws the boundary.
[`examples/names.fn`](examples/names.fn) trains the GPT from Karpathy's
[microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) on
a thousand names, and then writes new ones such as `jayle`, `karia` and `mareri`.
The [documentation](https://faun-lang.github.io/neural/) lists the API.

## Speed

Training `examples/names.fn` takes 0.02x the time of
[the same model](benchmarks/names.py) in plain Python, which computes on single
numbers as microgpt does. Some of the difference comes from `Value.dot`, which records
one step where the Python records one for each addition and multiplication.

PyTorch computes on whole matrices and can use a graphics card. It is a better choice
for a model with more than a few thousand parameters.

## Design

A `Value` is a single number. With matrices, every operation could fail because two
shapes don't match, and Faun would have to return that as an error from each one.

`gradient` takes the loss as a function, as in JAX and Haskell's
[ad](https://hackage.haskell.org/package/ad). micrograd stores gradients in the
parameters, so a training loop there has to reset them before each step. Here each
call returns a new list.

Parameters are a list of floats, and a `Network` describes only the shape. To save a
trained network, write out the list.

Faun can't tell whether two equal values are the same one, which a gradient has to
know when a value is used twice. Each value therefore has a 64-bit key computed from
the values it came from and their slopes. In a computation of a million values, the
chance that two different ones get the same key, which would make the gradient wrong,
is about 1 in 40 million.

`cross_entropy` takes the network's outputs directly, as in PyTorch. Computing
`softmax` first and then the logarithm can round a small probability to 0 and give an
infinite loss.

Gradients of gradients aren't supported.

## How to add to your project

Each [release](https://github.com/faun-lang/neural/releases)'s notes give the line to
add to your package's `uses`.

## Releasing

Push a version tag. The release workflow tests the library, bundles it,
publishes the bundle on the tag's release, and publishes the documentation
to GitHub Pages.

## License

[Zero-Clause BSD](LICENSE), as Faun is.
