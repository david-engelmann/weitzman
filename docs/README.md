# weitzman documentation

Plain-English overview and quickstart live in [../README.md](../README.md).

## Install

```sh
pip install weitzman   # Python 3.9+ (prebuilt wheels)
cargo add weitzman   # Rust
```

| Page | Read it for |
| :--- | :--- |
| [design.md](./design.md) | The problem weitzman solves, why it matters, the mechanism, and its measured results with the commands that reproduce them |
| [reservation-prices.md](./reservation-prices.md) | The four value priors, how each reservation price is solved, and input rules |
| [scheduler.md](./scheduler.md) | The stopping rule, prerequisites, parallel batches, offline evaluation, and snapshots |
| [learning.md](./learning.md) | Carrying realized outcomes into a box's prior between episodes with `update_prior` |
| [python-and-benchmark.md](./python-and-benchmark.md) | Building the Python extension, reproducing the README benchmark, and regenerating the demo images |

The API reference is the rustdoc for the `weitzman` crate. Build it locally with `cargo doc -p weitzman --no-deps --open`.

Runnable examples live in [crates/weitzman/examples](../crates/weitzman/examples) for Rust and [examples](../examples) for Python. [examples/README.md](../examples/README.md) lists each one with the command to run it and its output.
