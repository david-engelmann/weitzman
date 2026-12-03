# weitzman documentation

| Page | Read it for |
| :--- | :--- |
| [reservation-prices.md](./reservation-prices.md) | The four value priors, how each reservation price is solved, and input rules |
| [scheduler.md](./scheduler.md) | The stopping rule, prerequisites, parallel batches, offline evaluation, and snapshots |
| [learning.md](./learning.md) | Carrying realized outcomes into a box's prior between episodes with `update_prior` |
| [python-and-benchmark.md](./python-and-benchmark.md) | Building the Python extension and reproducing the README benchmark |

The API reference is the rustdoc for the `weitzman` crate. Build it locally with `cargo doc -p weitzman --no-deps --open`.

Runnable examples live in [crates/weitzman/examples](../crates/weitzman/examples) for Rust and [examples](../examples) for Python.
