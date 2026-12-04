# Magnetic Levelling Solver

A joint levelling solver for magnetic surveys — and, more importantly, **an identifiability analysis
that says which corrections the data cannot support.**

MIT licensed. Pure numpy/pandas/scipy. Runs offline on simulated surveys with known truth.

## The problem

A magnetic survey is flown as a set of lines over hours. Between them sit several nuisance signals:

- **per-line and per-sortie datum offsets** — the field as recorded steps between flights
- **diurnal drift** — the Earth's field varies through the day
- **heading error** — the aircraft's own signature depends on which way it is pointing

Removing them is called levelling, and the usual approach corrects each one separately, in sequence.
That lets error launder between stages: whatever the diurnal step fails to remove is available for the
heading step to absorb, and whatever survives both gets absorbed by the datum fit.

The expensive failure follows. **Levelling can manufacture an anomaly.** Absorb real long-wavelength
geology into the datum terms and the residual grid shows a feature that was never in the ground — and
nothing in the output says so. There is no exception, no residual blow-up, just a clean map.

## What makes it hard

Solving all the terms together, in one sparse least-squares adjustment against the crossovers, is the
straightforward part. The hard part is that **the system is not fully identifiable, and how badly
depends on the survey**.

- Adding the same constant to every line changes no crossing. The system is rank deficient by one
  before anything else, and needs a datum constraint.
- A disconnected tie network is rank deficient by the number of components, not by one.
- Heading error, diurnal drift and per-sortie datums are collinear over short spans. With few tie
  lines — or **none**, which happens — the datums are not separable at all.
- Crossover residuals are contaminated by real geology, so a solver that minimises them without
  constraint will happily eat the signal it was meant to preserve.

So the goal is not a solver that always returns an answer. It is a solver that **returns the
unidentifiable combinations by name** instead of fitting them anyway.

## The bar

> Against simulated surveys with injected datum offsets, heading error and diurnal drift: recover each
> within a stated tolerance when the crossovers suffice, and **name the unidentifiable parameter
> combinations when they do not.** LSQR's reported null space is checked against a dense SVD null
> space on small cases. A channel planted within 3° of the flight-line azimuth must survive the
> solver — the sequential decorrugation baseline is expected to remove it. On surveys with no planted
> anomaly, measure the false-discovery rate with a confidence interval over many realisations.

The forward model is the oracle: closed-form dipole, sphere and prism total-field responses mean the
truth is known exactly, which is what makes any of this checkable.

## What is here today

Extracted from `magsurvey`, a drone-magnetometer processing pipeline, and published as the starting
point for the solver.

| Module | Lines | What it does |
|---|---|---|
| `src/mlev/tielines.py` | 604 | Sparse LSQR tie-line adjustment solving an offset and a linear drift per line; detects disconnected networks and reports floating datums |
| `src/mlev/leveling.py` | 233 | The sequential steps as they stand today, including the grid decorrugation that strips line-parallel striping |
| `src/mlev/forward.py` | 127 | Closed-form dipole, sphere, prism and channel total-field models, plus a synthetic flight generator |

31 tests pass:

```
pip install -e ".[test]"
pytest
```

**What is not here, and is the work:** sortie datums and heading error in the same system as the
per-line terms; the observatory record as a weighted prior rather than a pre-applied correction; the
null-space report; and a simulator rich enough to plant known offsets and a known source together.

### On decorrugation

`leveling.py` contains a decorrugation step that removes line-parallel striping from the gridded data.
It treats the symptom, and it is dangerous for exactly the case this project exists to resolve: a real
geological feature running parallel to the flight lines is indistinguishable, to that filter, from a
levelling artifact. A solver that works on the observations rather than the grid is the principled
replacement, and decorrugation stays as the baseline to beat.

## Planned work

1. Simulator producing surveys with known datum offsets, drift, heading error, terrain-following
   altitude and a planted source.
2. Crossover extraction and the joint sparse system, extending `tielines.py`.
3. Identifiability and null-space reporting, validated against dense SVD on small cases.
4. Scaling to 1–2 million samples.
5. False-discovery rate and confidence intervals over many simulated surveys with no planted anomaly.

## Data

No real survey data is present and none will be added. Every case is generated by the forward model,
so the truth is known by construction — which is the whole point: real surveys cannot validate a
recovery, because nobody has dug the hole.

## Licence

MIT — see `LICENSE`.
