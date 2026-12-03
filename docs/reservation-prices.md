# Reservation prices

Weitzman (1979) studies a set of closed boxes. Opening box `i` costs `c_i` and reveals a value `V_i` drawn from a known prior. The searcher keeps the best value found. Each box gets a reservation price `sigma_i`, the threshold at which paying `c_i` to open the box breaks even:

```text
E[max(V_i - sigma_i, 0)] = c_i
```

For independent boxes, the optimal policy opens boxes in descending `sigma_i` and stops as soon as the best value in hand is at least the highest `sigma_i` among boxes still closed.

## Priors

Every constructor takes an `id`, a `cost`, the prior's parameters, and a list of prerequisite ids. The id must be non-empty and unique, and the cost must be finite and greater than 0.

| Constructor | Prior | Parameter rules | How `sigma` is solved |
| :--- | :--- | :--- | :--- |
| `CandidateBox::discrete` | Finite support `values` with probabilities `probs` | Same non-zero length, finite values, nonnegative probabilities that sum to 1 within `1e-7` | Closed form over the sorted support |
| `CandidateBox::uniform` | Uniform on `[low, high]` | Finite, `low < high` | Closed form |
| `CandidateBox::normal` | Normal with `mean` and `std_dev` | Finite mean, `std_dev > 0` | Safeguarded Newton iteration on the standard normal loss function |
| `CandidateBox::beta` | `shift + scale * Beta(alpha, beta)` | `alpha > 0`, `beta > 0`, `scale > 0`, finite `shift` | Bracketed root search on the unit interval |

Discrete probabilities are renormalized after validation. Invalid parameters return `WeitzmanError::InvalidDistribution` with a reason string.

## Per-box helpers

| Method | Returns |
| :--- | :--- |
| `expected_gross_value()` | Prior mean `E[V_i]` |
| `expected_excess(t)` | `E[max(V_i - t, 0)]` |
| `reservation_price()` | `sigma_i` |

For a uniform box whose cost is at least half its width, `cost >= (high - low) / 2`, the solution is the prior mean minus the cost, `sigma_i = (low + high) / 2 - cost`. Narrower costs give `sigma_i = high - sqrt(2 * (high - low) * cost)`.
