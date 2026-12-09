# TraceableEnergetics

Demonstrates that anelastic (and hence Boussinesq) dynamics are energetically traceable to the fully
compressible equations, using models built in the [ClimFlows](https://github.com/ClimFlows) ecosystem.

## Layout

```
src/               the TraceableEnergetics package: what the initial conditions of both models share (the
                   conservative variable of θ, the velocity of a mean flow and of a perturbation, noise), the
                   diagnostics of either model, and their output during a run (NetCDF or JLD2 data files, time series,
                   videos)
  energetics/        the energy budget: kernels and diagnostics
  reference_state/   the Lorenz reference state of available energy: placement of the parcels, reference heights,
                     available energy, tendency of the reference state, budgets of the available energy
  numerics/          interpolation, quadrature, minimisation, placement of masses, the transportation simplex
examples/          the gallery: short tutorials that show the code at work in both models, each writing to its own
                   output/ (untracked); being rewritten to the gallery template of notes/experiments/experiment_plan.md
  kelvin_helmholtz/          a shear layer in both models, side by side
  recording/                 the outputs of a run: data files and videos, and reading them back
  kelvin_helmholtz_budget/   the energy budget of a Kelvin-Helmholtz shear layer in both models
  thermohaline_lock_exchange/ the budgets of the available energy of a thermohaline lock exchange in both models
validation/        the verification studies of notes/experiments/experiment_plan.md, each with its checks (@testset)
                   and a quick variant (TE_QUICK=true):
  rest_state/                both models stay at rest (T1)
  reference_state/           FC2D's rest state as AN2D's reference profile (T4)
  exact_diffusion/           diffusion and viscous heating against exact solutions (N1)
  convergence/               RK4 energy drift and round-off, float types (N3)
tools/             helpers shared by scripts (setup.jl, budget figures, scales, stratification) and studies
notes/             specifications and plans (index in notes/README.md):
  models/            the two models (traceable_energetics.tex)
  energy_budget/     the energy budget and available energy (energy.tex)
  reference_state/   the APE reference state: specification, implementation plan, Python prototypes
  experiments/       the plan of tutorials, verification tests and validation experiments
test/              setups tests, canonical setups, diagnostics and outputs on both models; cross-model tests
```

The models are ordinary registered dependencies, developed in their own repositories:
[CFAnelastics](https://github.com/ClimFlows/CFAnelastics.jl) (AN2D) and
[CFCompressible](https://github.com/ClimFlows/CFCompressible.jl) (FC2D), with compat entries in `Project.toml`. Their
own test suites (conservation, walls, allocations) run in their repositories.

To record the energy budget during a run, pass the book of `TraceableEnergetics.diagnostics` to `loop`, which
otherwise hands its outputs the diagnostics of the model package:
`loop(state, model, time_scheme, params; outputs, book = diagnostics(model))`
(see examples/kelvin_helmholtz_budget/run.jl).

## Getting started

```bash
git clone https://github.com/ben-hatton/TraceableEnergetics.git
cd TraceableEnergetics
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t 4 --project=. test/runtests.jl
```

Scripts start with `include("<path to>/tools/setup.jl")`, which activates this environment and loads Revise.

## Updating or changing the models

`Manifest.toml` is untracked: to pick up new releases of the models run `Pkg.update(["CFAnelastics", "CFCompressible"])`,
and raise their compat entries when this repository needs a new feature. To change a model, develop it from a clone
of your fork (`Pkg.develop(path = "<clone>")`, which changes only the Manifest), push the branch to the fork and open a
pull request upstream; once it is released, `Pkg.free` the package and raise its compat entry here.
