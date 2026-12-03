# Python setup and benchmark

## Build the extension

From a clone, with Python 3.9 or later and a Rust toolchain:

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/weitzman-py/Cargo.toml
./.venv/bin/python examples/quickstart.py
```

The last command prints:

```text
frontier_reasoner    sigma= 88.09  cost= 6.00
specialist_tool      sigma= 84.80  cost= 1.80
fast_coder           sigma= 82.80  cost= 0.50
After observing 98.0 -> action=stop
```

In Python, `SearchStep.action` is the string `"probe"` or `"stop"`.

## Reproduce the benchmark

```bash
./.venv/bin/python benchmarks/bench_best_of_n.py
```

The script generates 5,000 seeded episodes over 8 candidates and compares three policies.

| Policy | Rule |
| :--- | :--- |
| weitzman (Pandora Box) | The reservation-price policy |
| Fixed Best-of-8 | Run all 8 candidates and keep the best |
| Cheapest-First (>=88) | Run candidates in ascending cost until one scores at least 88 |

After the policy table the script runs a learning leg. Over 300 seeded episodes, one tool advertises a Normal prior with mean 74 but pays from mean 45, next to two honestly calibrated tools. The static arm keeps the advertised priors. The learning arm calls `update_prior` after each episode with the rewards it observed, accumulating each box's prior strength from 25. The script prints both arms' mean net utility and the learned reservation order.

The policy table, the compute-saved line, and the learning-leg lines are deterministic and should match the README exactly. The runtime and wall time lines depend on the machine. The README provenance block records the machine and toolchain behind its timings, and [benchmarks/results/latest.json](../benchmarks/results/latest.json) holds the raw runs.

## Regenerate the demo images

`assets/quickstart-demo.svg` and `assets/demo.svg` are real terminal runs, rendered by [demo/capture.py](./demo/capture.py). The script runs a command, takes its standard output exactly as printed, and writes an SVG, so nothing in either image is typed by hand. It uses only the Python standard library. From the repository root:

```bash
python3 docs/demo/capture.py --out assets/quickstart-demo.svg --title "weitzman quickstart" --shown-command "cargo run -p weitzman --example quickstart" -- cargo run -q -p weitzman --example quickstart
```

After the Python setup above, the benchmark image:

```bash
./.venv/bin/python docs/demo/capture.py --out assets/demo.svg --title "weitzman sequential search benchmark" --shown-command "python benchmarks/bench_best_of_n.py" -- ./.venv/bin/python benchmarks/bench_best_of_n.py
```

The benchmark image includes the runtime and wall time lines, so regenerating it on another machine changes those two lines.
