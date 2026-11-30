# Scheduler

`PandoraScheduler::new(boxes, outside_option)` validates the boxes, resolves prerequisite ids, rejects cycles, and solves every reservation price once. `outside_option` is a value the caller already holds, for example a cached answer. Leave it as `None` when there is nothing in hand.

## Stepping

| Method | Effect |
| :--- | :--- |
| `reservations()` | All boxes with `sigma`, prior mean, cost, and prerequisites, highest `sigma` first |
| `next_action()` | A `SearchStep` that either probes one box or stops |
| `record_outcome(id, value)` | Marks the box open, adds its cost to the spend, and updates the best value |
| `current_best()`, `total_probe_spend()` | Best value so far and total cost paid |
| `reset()` | Clears observations and spend, keeps the solved prices |

`next_action()` picks the highest-`sigma` box whose prerequisites are all open. It returns `Stop` when that `sigma` is not above the best value in hand, or when no box can be opened. A `Stop` step carries `commit_id`, the id of the best box, `"outside_option"`, or none.

`record_outcome` rejects an unknown id, a non-finite value, a box that is already open, and a box whose prerequisites are still closed.

## Prerequisites

Pass ids in `prerequisite_ids` to require that other boxes be opened first. A box can have a high `sigma` and still wait, as `unit_tests` does in the batch example. The scheduler applies the descending-`sigma` rule to the boxes that are currently unlocked. The classic optimality result covers independent boxes without prerequisites, so treat the order under prerequisites as a principled rule rather than a proven optimum.

## Parallel batches

`next_batch(max_parallel)` starts from the box `next_action()` would choose, then walks the remaining unlocked boxes in descending `sigma`. It adds a box only when its estimated marginal gain over the boxes already chosen exceeds its cost. The estimate uses a fixed 16-point quantile grid, so it is a heuristic. `max_parallel` of 0 is an error.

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

## Offline evaluation

`evaluate_episodes(outcomes, cheapest_stop_threshold)` replays rows of realized values, one column per box in construction order, under three policies.

| Policy | Rule |
| :--- | :--- |
| weitzman | The reservation-price policy above, with prerequisites |
| best of all | Open every box |
| cheapest first | Open unlocked boxes in ascending cost until the best value reaches `cheapest_stop_threshold` |

The returned `FleetBenchmarkReport` gives, for each policy, net utility summed over episodes (best value minus spend), mean boxes opened per episode, and total spend. A row with the wrong number of columns returns `MatrixDimensionMismatch`.

## Snapshots

`to_bytes()` serializes the configuration and the live search state, and `from_bytes()` restores it. In Python the scheduler pickles through the same format.
