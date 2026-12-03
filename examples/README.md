# weitzman examples

Every example here runs from a clone and prints the output shown below it. The Rust examples live in [crates/weitzman/examples](../crates/weitzman/examples); the Python examples are in this folder.

| Example | Shows | Run |
| :--- | :--- | :--- |
| [quickstart.rs](../crates/weitzman/examples/quickstart.rs) | Reservation prices for three candidates and the stopping rule | `cargo run -p weitzman --example quickstart` |
| [batch.rs](../crates/weitzman/examples/batch.rs) | Prerequisites and parallel batch probing | `cargo run -p weitzman --example batch` |
| [learning.rs](../crates/weitzman/examples/learning.rs) | Folding observed rewards into a prior between episodes | `cargo run -p weitzman --example learning` |
| [offline_and_snapshots.rs](../crates/weitzman/examples/offline_and_snapshots.rs) | The reservation-price identity, offline policy evaluation, and a mid-search snapshot | `cargo run -p weitzman --example offline_and_snapshots` |
| [option_value.rs](../crates/weitzman/examples/option_value.rs) | How prior spread and cost move a reservation price, and a cheap uncertain box outranking a steady expensive one | `cargo run -p weitzman --example option_value` |
| [quickstart.py](./quickstart.py) | The Rust quickstart through the Python binding | `./.venv/bin/python examples/quickstart.py` |
| [learning.py](./learning.py) | The Rust learning example through the Python binding | `./.venv/bin/python examples/learning.py` |
| [batch.py](./batch.py) | The Rust batch example through the Python binding | `./.venv/bin/python examples/batch.py` |
| [offline_and_snapshots.py](./offline_and_snapshots.py) | The Rust offline_and_snapshots example through the Python binding | `./.venv/bin/python examples/offline_and_snapshots.py` |
| [option_value.py](./option_value.py) | The Rust option_value example through the Python binding | `./.venv/bin/python examples/option_value.py` |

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

### offline_and_snapshots

```bash
cargo run -p weitzman --example offline_and_snapshots
```

```text
cheap_draft   sigma= 73.68  E[max(V - sigma, 0)]=0.5000  cost=0.50
strong_model  sigma= 76.67  E[max(V - sigma, 0)]=4.0000  cost=4.00
long_shot     sigma= 90.00  E[max(V - sigma, 0)]=1.0000  cost=1.00
episodes=4
weitzman        net= 316.50  avg_probes=2.00  spend=16.50
open every box  net= 311.00  avg_probes=3.00  spend=22.00
cheapest-first  net= 299.00  avg_probes=2.50  spend=17.00
opened long_shot -> 10.0, current_best=Some(10.0), spend=1.00
snapshot of 241 bytes; restored next step matches = true
next step: Probe ["strong_model"]
```

The first three lines check the defining identity: at each box's `sigma`, the expected excess `E[max(V - sigma, 0)]` equals its cost, for a Uniform, a Normal and a Discrete prior. `evaluate_episodes` then replays four rows of realized outcomes under three policies: the reservation-price policy, opening every box, and cheapest-first stopping at 75. On these rows the reservation-price policy opens 2 boxes per episode on average and keeps the highest net utility. The last lines open one box, save the scheduler to bytes, and check that the restored scheduler recommends the same next step. [docs/scheduler.md](../docs/scheduler.md) covers offline evaluation and snapshots.

### option_value

```bash
cargo run -p weitzman --example option_value
```

```text
mean 70, cost 1.00, varying std_dev
  std_dev=  2.0  sigma= 69.62
  std_dev=  5.0  sigma= 72.46
  std_dev= 10.0  sigma= 79.02
  std_dev= 20.0  sigma= 95.11
mean 70, std_dev 10, varying cost
  cost=  0.10  sigma= 89.38
  cost=  1.00  sigma= 79.02
  cost=  4.00  sigma= 69.98
  cost= 10.00  sigma= 61.01
ranking by sigma, not by mean
  cheap_uncertain  E[V]= 68.00  cost= 0.50  sigma= 89.64
  pricey_steady    E[V]= 78.00  cost= 6.00  sigma= 72.13
```

With the mean fixed, a wider prior raises `sigma` and a higher cost lowers it. That is why `cheap_uncertain`, with a mean of 68, is opened before `pricey_steady`, with a mean of 78.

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

```bash
./.venv/bin/python examples/learning.py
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

The output matches the Rust learning example line for line.

```bash
./.venv/bin/python examples/batch.py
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

```bash
./.venv/bin/python examples/offline_and_snapshots.py
```

```text
cheap_draft   sigma= 73.68  E[max(V - sigma, 0)]=0.5000  cost=0.50
strong_model  sigma= 76.67  E[max(V - sigma, 0)]=4.0000  cost=4.00
long_shot     sigma= 90.00  E[max(V - sigma, 0)]=1.0000  cost=1.00
episodes=4
weitzman        net= 316.50  avg_probes=2.00  spend=16.50
open every box  net= 311.00  avg_probes=3.00  spend=22.00
cheapest-first  net= 299.00  avg_probes=2.50  spend=17.00
opened long_shot -> 10.0, current_best=10.0, spend=1.00
snapshot of 241 bytes; restored next step matches = True
next step: Probe ["strong_model"]
```

```bash
./.venv/bin/python examples/option_value.py
```

```text
mean 70, cost 1.00, varying std_dev
  std_dev=  2.0  sigma= 69.62
  std_dev=  5.0  sigma= 72.46
  std_dev= 10.0  sigma= 79.02
  std_dev= 20.0  sigma= 95.11
mean 70, std_dev 10, varying cost
  cost=  0.10  sigma= 89.38
  cost=  1.00  sigma= 79.02
  cost=  4.00  sigma= 69.98
  cost= 10.00  sigma= 61.01
ranking by sigma, not by mean
  cheap_uncertain  E[V]= 68.00  cost= 0.50  sigma= 89.64
  pricey_steady    E[V]= 78.00  cost= 6.00  sigma= 72.13
```

`batch.py` and `option_value.py` print exactly what their Rust examples print. `offline_and_snapshots.py` matches the Rust run except that Python shows the current best as `10.0` rather than `Some(10.0)`, and `True` rather than `true`. In Python, `total_probe_spend` and `current_best` are properties.
