# Across-episode learning

`PandoraScheduler::update_prior(box_id, observations, prior_strength)` folds realized rewards from earlier episodes into one box's prior. The posterior stays in the same family, the box's reservation price is recomputed, and the probe order is re-sorted. The method returns the box's new `BoxReservation`.

Apply updates between episodes. The call is refused with `AlreadyOpened` for a box opened in the current episode, so call `reset()` first or use a fresh scheduler. An empty `observations` slice leaves the prior unchanged. Non-finite observations are refused with `InvalidRealizedValue`.

## Update rule per prior family

| Prior | Update | Role of `prior_strength` |
| :--- | :--- | :--- |
| `Beta` | Beta-Bernoulli on the normalized outcome `y = (v - shift) / scale`, so `alpha += sum(y)` and `beta += sum(1 - y)` | Ignored, the prior's strength is `alpha + beta`. Observations outside `[shift, shift + scale]` are refused |
| `Normal` | Normal-Normal with known noise, `mean' = (k * mean + sum(x)) / (k + n)` and `std_dev' = std_dev * sqrt(k / (k + n))` | The prior's weight `k` in pseudo-observations, must be greater than 0 |
| `Discrete` | Dirichlet-multinomial, each observation counted at its nearest support atom, `p_j' = (k * p_j + c_j) / (k + n)` | Total prior concentration `k` |
| `Uniform` | Refused with `InvalidDistribution`, the family has no conjugate update | Not used |

For `Normal` and `Discrete`, sequential updates compose exactly when you pass the accumulated strength `k + n` from the previous update as the next `prior_strength`.

The same update is available on a single box as `CandidateBox::update_prior(observations, prior_strength)` and on a distribution as `RewardDistribution::updated(id, observations, prior_strength)`.

## Python

The extension exposes `PandoraScheduler.update_prior(box_id, observations, prior_strength=25.0)`, which updates in place and returns a `BoxReservation`, and `CandidateBox.update_prior(observations, prior_strength=25.0)`, which returns a new `CandidateBox` and leaves the original unchanged.

## Run it

```bash
cargo run -q -p weitzman --example learning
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

With `prior_strength = 4.0` and five observations averaging 45.4, the posterior mean is `(4 * 74 + 227) / 9 = 58.11`. The tool that advertised the higher mean drops behind the honest one.

The README benchmark's learning leg runs the same idea over 300 episodes. See [python-and-benchmark.md](./python-and-benchmark.md) for how to reproduce it.
