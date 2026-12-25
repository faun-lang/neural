# Neural

Follow [Faun's style guide](https://github.com/faun-lang/faun/blob/main/docs/STYLE.md)
for the API, its documentation and its `expect` examples.

Before a commit:

```sh
faun test src/neural.fn
for example in examples/*.fn; do faun test "$example"; done
faun docs src/neural.fn -o site --deny-warnings
```

A new operation on `Value` needs an `is_measured` test in `src/value.fn`.
