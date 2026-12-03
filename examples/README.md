# weitzman examples

Every example here runs from a clone and prints the output shown below it. The Rust examples live in [crates/weitzman/examples](../crates/weitzman/examples); the Python example is in this folder.

| Example | Shows | Run |
| :--- | :--- | :--- |
| [quickstart.rs](../crates/weitzman/examples/quickstart.rs) | Reservation prices for three candidates and the stopping rule | `cargo run -p weitzman --example quickstart` |
| [batch.rs](../crates/weitzman/examples/batch.rs) | Prerequisites and parallel batch probing | `cargo run -p weitzman --example batch` |
| [learning.rs](../crates/weitzman/examples/learning.rs) | Folding observed rewards into a prior between episodes | `cargo run -p weitzman --example learning` |
| [quickstart.py](./quickstart.py) | The Rust quickstart through the Python binding | `./.venv/bin/python examples/quickstart.py` |

## Rust

### quickstart

```bash
cargo run -p weitzman --example quickstart
```

```text
frontier_reasoner    sigma= 88.09  E[V]= 82.70  cost= 6.00
specialist_tool      sigma= 84.80  E[V]= 78.00  cost= 1.80
fast_coder           sigma= 82.80  E[V]= 62.50  cost= 0.50
After observing 98.0 -> Stop
```

The scheduler probes `frontier_reasoner`, the highest `sigma`. After it returns 98.0, no remaining `sigma` is above that value, so the search stops. [assets/quickstart-demo.svg](../assets/quickstart-demo.svg) is a capture of this run.

### batch

```bash
cargo run -p weitzman --example batch
```

```text
unit_tests   sigma= 93.68  cost=0.50  after=["draft_patch"]
draft_patch  sigma= 82.00  cost=1.00  after=[]
big_model    sigma= 79.70  cost=5.00  after=[]
small_model  sigma= 79.60  cost=0.40  after=[]
batch of up to 3 -> ["draft_patch", "big_model", "small_model"]
after draft_patch=74.0 -> Probe ["unit_tests"]
probe spend so far: 1.00
```

`unit_tests` has the highest price but can only be opened after `draft_patch`, so the first batch starts with `draft_patch`.

### learning

```bash
cargo run -p weitzman --example learning
```

```text
Advertised priors
  overhyped_model  sigma= 88.32  E[V]= 74.00
  mid_coder        sigma= 72.76  E[V]= 70.00
Updated overhyped_model: sigma=65.71  E[V]=58.11
Learned priors
  mid_coder        sigma= 72.76  E[V]= 70.00
  overhyped_model  sigma= 65.71  E[V]= 58.11
```

`overhyped_model` advertises a higher mean than it delivers. After `update_prior` folds in the observed rewards, its `sigma` drops below `mid_coder`'s and the probe order flips.

## Python

Build the extension first, as described in [docs/python-and-benchmark.md](../docs/python-and-benchmark.md):

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/weitzman-py/Cargo.toml
```

Then:

```bash
./.venv/bin/python examples/quickstart.py
```

```text
frontier_reasoner    sigma= 88.09  cost= 6.00
specialist_tool      sigma= 84.80  cost= 1.80
fast_coder           sigma= 82.80  cost= 0.50
After observing 98.0 -> action=stop
```

In Python, `SearchStep.action` is the string `"probe"` or `"stop"`.
