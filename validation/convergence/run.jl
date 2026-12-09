# # N3 · The energy drift of RK4, and the round-off floor
#
# Both models conserve energy semi-discretely: d/dt ∫ρ (K + P) dV = 0 for the inviscid, non-diffusive equations in a
# closed box, to round-off. The time scheme does not. For a linear system whose operator is skew-symmetric in the energy
# norm, each eigenmode of frequency ω is multiplied at each step of RK4 by R(iy), y = ω Δt, with
#     |R(iy)|² = 1 - y⁶/72 + y⁸/576,
# so that after n steps its energy is |R(iy)|²ⁿ times its initial energy: the relative loss over a time T is about
# T ω⁶ Δt⁵ / 72, of slope 5 in Δt, one order higher than the error of the solution. This script checks this law,
# slope and prefactor, mode by mode:
#
# - (a) AN2D: standing internal gravity waves in a uniform stratification N² = g α_T ∂θ/∂z. The equation of state is
#   linear and incompressible (α_TT = γ = α_p = 0) and the reference density uniform, ρ_R = ρ0, so that the buoyancy
#   is exactly b = g α_T (θ - T0), the modes are exact discrete eigenvectors, and their frequency is that of the
#   C-grid, ω = N cos(k_z Δz / 2) k̂_x / |k̂| (b is averaged from the cells to the w-faces, and w back to the cells).
#   Their energy is the quadratic form K + ½ ∫ρ0 b'² / N² dV, with b' the buoyancy of the departure from the rest
#   state;
# - (a) FC2D: standing acoustic modes in a uniform fluid (θ = T0, q = q0, g = 1e-6 m s⁻² for the balanced density, as in
#   exact_diffusion), of discrete frequency ω = c |k̂|. Their energy is the model's own energy, written without
#   cancellation (see below);
# - (a) FC2D at its CFL limit: with `cfl = 0.9`, the fastest acoustic mode has y = 0.9 √8 ≈ 2.55, and RK4 multiplies
#   its amplitude by |R(2.55 i)| ≈ 0.52 at each step: the time scheme filters the shortest sound waves, a sink of
#   energy that appears in the energy budget of every FC2D run;
# - (b) both models: the cellular flow ψ = ψ0 sin(k x) sin(m z), a steady solution of the Euler equations, made
#   unsteady by a weak perturbation of θ (g = 10 m s⁻²). For a nonlinear flow RK4's local error is not a pure phase
#   error, and the drift of E has the order of RK4's global error, Δt⁴, not Δt⁵. The run lasts one turnover: later,
#   the cells draw θ into filaments, the frequency content of the flow rises, and the drift grows faster than the time
#   (over three turnovers the fitted slope is 4.6). For FC2D, whose time step is set by sound, the flow's own y is
#   about 1e-5, and the drift comes from its weak acoustic transient.
#
# The model's own energy E = ∫ρ (K + P) dV cannot measure these drifts directly: P ≈ -100 J kg⁻¹ is a difference of
# enthalpies h ≈ c_p0 T0 ≈ 1.1e6 J kg⁻¹, so that each step rounds E by about eps M c_p0 T0 ≈ 1e-7 J m⁻¹ (M is the
# mass per unit length), while a wave of 1e-3 m s⁻¹ holds 1e-4 J m⁻¹ (see exact_diffusion). With a linear equation of
# state, h at p0 is linear in θ, h(p0, θ, q) = c_p0 θ + const, and the part c_p0 ∫ρθ dV of E is a linear invariant,
# which RK4 conserves exactly: E without it is written in closed form, without the cancellation:
#
# - AN2D, P = h(p_R, θ, q) - p_R/ρ_R + g z with h(p, θ, q) = h(p0, θ, q) + v(θ, q)(p - p0) (α_p = 0):
#       E - c_p0 ∫ρ_R θ dV = ∫ρ_R K dV + ∫ρ_R v0 α_T (p_R - p0) θ dV + const;
# - FC2D, P = e + g z with e(v, θ, q) = h(p0, θ, q) - p0 v + (v_θ - v)² / (2 v0 α_p), where v_θ = v(p0, θ, q) and
#   v = v_θ - v0 α_p (p - p0) (the internal energy of a fluid of compressibility α_p, integrated along v at fixed θ):
#       E - c_p0 ∫ρθ dV = ∫ρ K dV + ∫ρ (v_θ - v)² / (2 v0 α_p) dV + g ∫ρ z dV + const.
#
# Both are checked against the book's E where the drift is large. For AN2D this exact energy and the quadratic wave
# energy differ: the wave energy decays as |R|²ⁿ, but E loses only about half of it. RK4's damping of θ' keeps
# ∫ρθ dV (a linear invariant) but changes the distribution of θ, as mixing would, and the potential energy of the
# lost waves goes into the background state: the Lorenz reference state of the run shows it, as the script prints.
#
# Last, (c) the round-off floor of the semi-discrete budget: the residual d/dt E - (boundary fluxes) at t = 0, from the
# tendencies (`integrated_budget_residual`), on three grids.
#
# References: energy behaviour of Runge–Kutta methods, [Hairer, Lubich & Wanner 2006](https://doi.org/10.1007/3-540-30666-8).
#
# Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/convergence/run.jl
#     TE_QUICK=true julia -t 4 --project=. validation/convergence/run.jl
#
# Wall time on 4 threads: about 3.5 min for either variant (the full one has more values of y in (a)).

include(joinpath(@__DIR__, "..", "..", "tools", "setup.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "experiments.jl"))

using Test, Printf
using TraceableEnergetics, CFAnelastics, CFCompressible
using CFBoxes, CFDiffusionSchemes, ClimFluids, CFTimeSchemes
using CFPlanets: Tank2D
using CookBooks: CookBooks
using MutatingOrNot: void
using CairoMakie

# ## Parameters
#
# A box of 32 × 16 cells, Lx = 1 m, Lz = 0.5 m, so that Δx = Δz. (a) runs each mode for a whole number of periods (4 for the
# gravity waves, 8 for the sound waves) at several values of y = ω Δt; the shortest acoustic modes reach the largest y,
# since FC2D's time step is bounded by its fastest sound wave (y ≤ 2.83 for it). (b) runs the cellular flow at several Δt.
quick = quick_run()
params = (; Mx = 32, Mz = 16, Lx = 1.0, Lz = 0.5,
          Δθ = 1.0,                   # θ difference across the box of the gravity-wave runs [K]: N² = g α_T Δθ / Lz
          w_wave = 1e-4,              # vertical velocity of the gravity modes [m s⁻¹]: k_z ξ ≤ 0.05, ξ = w/ω
          w_check = 1e-3,             # that of the check of AN2D's exact E against the book's E
          ε_sound = 1e-5,             # relative density perturbation of the acoustic modes (the Mach number)
          gravity_modes = ((1, 1), (2, 1), (1, 2)),      # (m, n): k_x = 2π m / Lx, k_z = π n / Lz
          gravity_y = quick ? (0.1, 0.4, 1.6) : (0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
          gravity_periods = 4,
          sound_modes = (((1, 1), quick ? (0.1, 0.2) : (0.05, 0.1, 0.2)), ((8, 8), quick ? (0.4, 1.6) : (0.4, 0.8, 1.6))),
          sound_periods = 8,
          U = 1e-2,                   # velocity of the cellular flow [m s⁻¹]
          δθ = 0.1,                   # its θ perturbation [K]
          cell_time_an = 50.0,        # one turnover Lz / U: later, the cells draw θ into filaments and the drift grows
                                      ## faster than the time, as the frequency content of the flow rises
          cell_dt_an = (1.0, 2.0, 4.0),       # below 1 s the drift reaches a floor of about 1e-10 K(0)
          cell_time_fc = quick ? 0.5 : 2.0,
          cell_steps_fc = (1, 2, 4, 8),         # Δt = (FC2D's limit at cfl = 0.9) / these
          floor_grids = ((16, 8), (32, 16), (64, 32)))

# ## The fluids, the boxes and the models (see validation/rest_state for each choice)
T0, q0, ρ0, p0 = 280.0, 0.035, 1000.0, 1e5
Cp0, α_T, α_p = 4000.0, 2e-4, 1e-6
linear_eos(α_p) = (; p0, T0, q0, Cp0, v0 = 1 / ρ0, α_T, α_q = 0.8, α_p, M_s = 3.14038218e-2, R = 8.31446261815324,
                   α_TT = 0.0, γ = 0.0)
fluid_an = NonlinearBinaryFluid(:potential_temperature, linear_eos(0.0))      # incompressible: AN2D
fluid_fc = NonlinearBinaryFluid(:potential_temperature, linear_eos(α_p))      # c = √(v0/α_p) ≈ 31.6 m s⁻¹: FC2D
stratified = Tank2D(Lx = params.Lx, Lz = params.Lz, g = 10.0)
uniform = Tank2D(Lx = params.Lx, Lz = params.Lz, g = 1e-6)

# Inviscid, non-diffusive physics in a closed box with free-slip, insulating walls
function physics(space, fluid; Mx = params.Mx, Mz = params.Mz)
    domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))
    closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
    return (; mgr = VectorizedCPU(), domain, space, fluid, spatial_scheme = Centred2(), vortex_scheme = VortexEnergyCons(),
            thermoflux_scheme = ThermoFluxConsistent(k_T = 0.0, k_q = 0.0), viscosity_scheme = ViscosityScheme(dyn_visc = 0.0),
            boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed))
end
# AN2D about the uniform reference density ρ0, with p_R = p0 at the bottom (z0 = 0)
an_model(phys) = AN2D((; phys..., buoyancy_scheme = ThermodynamicForcing(),
                       anelastic_reference = AnelasticReference(phys.domain, phys.space, fill(ρ0, length(interior_cells(phys.domain, 2))); pref = p0),
                       gauge_offset = 0.0))

# ## Helpers: initial states, wavenumbers, RK4, runs, energies
#
# The state of θ(x, z) (the fluids carry θ, their conservative variable), of uniform composition q0, with the
# perturbation of mass streamfunction ψ(X, Z) (none of the flows here has a mean flow), from each model's constructor:
# AN2D's tracers times its reference density, FC2D's at the balanced density of each column, with p0 at the bottom.
initial_state(model::AN2D; θ, ψ = (X, Z) -> 0.0) =
    CFAnelastics.initialize(model; consvar = θ, q = (x, z) -> q0, velocity = perturbation_velocity(model, ψ))
function initial_state(model::FC2D; θ, ψ = (X, Z) -> 0.0)
    density = CFCompressible.balanced_density(model; consvar = θ, q = (x, z) -> q0, pref = p0)
    return CFCompressible.initialize(model; density, consvar = θ, q = (x, z) -> q0, velocity = perturbation_velocity(model, ψ; density))
end

k̂²(k, Δ) = 4 * sin(k * Δ / 2)^2 / Δ^2
# RK4's factor of the energy of a mode per step, |R(iy)|²
rk4_energy_factor(y) = 1 - y^6 / 72 + y^8 / 576
# the heights of the cell centres, and of the w-faces
cell_heights(model) = ((1:length(interior_cells(model.domain, 2))) .- 0.5) .* model.dz
cell_columns(model) = ((1:length(interior_cells(model.domain, 1))) .- 0.5) .* model.dx

# Advance `state` by `steps` steps of RK4 of length dt, in one slice of `loop`; the step that `loop` takes is that of its
# CFL condition, read back from it, and must be dt. `loop` takes ceil(slice / dt_max) steps: dt_max is a little above dt,
# so that the rounding of (steps dt) / dt cannot add a step.
function advance!(model, state, dt, steps; cfl = 10.0)
    loop, cfl_condition = model isa FC2D ? (CFCompressible.loop, CFCompressible.Loops.cfl_condition) :
                                           (CFAnelastics.loop, CFAnelastics.cfl_condition)
    scheme = CFTimeSchemes.RungeKutta4(model)
    slice_size, dt_max = steps * dt, dt * (1 + 1e-12)
    Δt, n = cfl_condition(model, scheme, state, cfl, slice_size, dt_max)
    @assert Δt ≈ dt && n == steps "the CFL condition sets the step: $Δt s, $n steps"
    loop(state, model, scheme, (; Nslice = 1, slice_size, dt_max, cfl))
    return state
end

# The integrals of the diagnostics book: K, P, the residual of the semi-discrete budget, and Σ|∂ₜ(ρP)| ΔV, the size of
# the terms that cancel in the integral of the tendency of ρP [W m⁻¹]
function book_integrals(model, state; book = diagnostics(model))
    dstate, scratch = CFTimeSchemes.tendencies!(void, void, model, state, 0.0)
    session = open(book; state, dstate, scratch, model)
    values = map(name -> CookBooks.get(session, name),
                 (; K = :integrated_kinetic_energy, P = :integrated_potential_energy, residual = :integrated_budget_residual))
    tendency_size = sum(abs, interior(model.domain, CookBooks.get(session, :dρP))) * model.dx * model.dz
    close(session)
    return (; values..., tendency_size)
end

# The interior of a cell array, and the interior u- and w-faces (periodic x: Mx u-faces; the wall w-faces included)
cells(model, a) = interior(model.domain, a)
u_faces(model, u) = u[interior_faces(model.domain, 1), interior_cells(model.domain, 2)]
w_faces(model, w) = w[interior_cells(model.domain, 1), interior_faces(model.domain, 2)]

# θ of the interior cells
θ_cells(model::AN2D, state) = cells(model, view(state.m, :, :, 1)) ./ ρ0
θ_cells(model::FC2D, state) = cells(model, view(state.m, :, :, 2)) ./ cells(model, view(state.m, :, :, 1))

# E without c_p0 ∫ρθ dV (see the header), up to a constant [J m⁻¹]: AN2D ...
function exact_energy(model::AN2D, state)
    (; dx, dz, reference) = model
    p_R = reshape(reference.p_R[interior_cells(model.domain, 2)], 1, :)
    K = book_integrals(model, state).K
    return K + sum(ρ0 .* (α_T / ρ0) .* (p_R .- p0) .* θ_cells(model, state)) * dx * dz
end
# ... and FC2D, with v_θ - v = v0 (1 + α_T (θ - T0)) - 1/ρ
function exact_energy(model::FC2D, state)
    (; dx, dz, space) = model
    ρ = cells(model, view(state.m, :, :, 1))
    v0 = 1 / ρ0
    Δv = v0 .* (1 .+ α_T .* (θ_cells(model, state) .- T0)) .- 1 ./ ρ
    z = reshape(cell_heights(model), 1, :)
    K = book_integrals(model, state).K
    return K + sum(ρ .* Δv .^ 2 ./ (2v0 * α_p) .+ space.g .* z .* (ρ .- ρ0)) * dx * dz
end

# ## (a) AN2D: standing gravity waves
#
# The rest state θ = T0 + Δθ z / Lz, and a mode of mass streamfunction ψ = ψ0 sin(k_x X) sin(k_z Z) (vertices), with
# ψ0 = ρ0 w / k_x: w = w_wave cos(k_x x) sin(k_z z), b' = 0 at t = 0. Its energy, K + ½ ∫ρ0 b'² / N² dV.
an = an_model(physics(stratified, fluid_an))
N² = stratified.g * α_T * params.Δθ / params.Lz
θ_rest(x, z) = T0 + params.Δθ * z / params.Lz
function wave_energy(model::AN2D, state)
    b′ = stratified.g * α_T .* (θ_cells(model, state) .- θ_rest.(0, reshape(cell_heights(model), 1, :)))
    return book_integrals(model, state).K + sum(ρ0 .* b′ .^ 2) / (2N²) * model.dx * model.dz
end
gravity_frequency(model, kx, kz) = sqrt(N²) * cos(kz * model.dz / 2) * sqrt(k̂²(kx, model.dx) / (k̂²(kx, model.dx) + k̂²(kz, model.dz)))

gravity = map(params.gravity_modes) do (m, n)
    kx, kz = 2π * m / params.Lx, π * n / params.Lz
    ω = gravity_frequency(an, kx, kz)
    ψ0 = ρ0 * params.w_wave / kx
    ψ_mode(X, Z) = ψ0 * sin(kx * X) * sin(kz * Z)
    ## RK4 is stable for y < 2.83: the round-off excites every mode, so that the fastest, ω ≈ N, sets the limit
    ys = filter(y -> sqrt(N²) * y / ω < 2.5, params.gravity_y)
    runs = map(ys) do y
        dt = y / ω
        steps = round(Int, params.gravity_periods * 2π / ω / dt)
        state = initial_state(an; θ = θ_rest, ψ = ψ_mode)
        W0, E0 = wave_energy(an, state), exact_energy(an, state)
        advance!(an, state, dt, steps)
        loss = wave_energy(an, state) / W0 - 1
        (; y, dt, steps, loss, predicted = rk4_energy_factor(y)^steps - 1,
           exact = (exact_energy(an, state) - E0) / W0)          # the drift of E, relative to the wave energy
    end
    ## the nonlinear correction to the loss is about (k_z ξ)²/10 (measured with w = 1e-3), with ξ = w/ω the displacement
    (; m, n, ω, runs, kξ = kz * params.w_wave / ω)
end

# The check of the exact E against the book's E, on the mode (1, 1) at a larger amplitude, where E's drift clears the
# book's round-off; and the Lorenz split of the drift: the available energy AE carries the wave loss, the background
# potential energy BPE gains part of it (AE of the discrete parcels of a 32 × 16 grid differs from the quadratic APE by
# up to 20%, so that the split is approximate).
lorenz = AnelasticLorenzReference(an, ExactRearrangement())
lorenz_book = diagnostics(an; reference_state = lorenz)
function lorenz_split(state)
    reference_state!(lorenz, an, state)
    dstate, scratch = CFTimeSchemes.tendencies!(void, void, an, state, 0.0)
    session = open(lorenz_book; state, dstate, scratch, model = an)
    values = map(name -> CookBooks.get(session, name), (; AE = :integrated_AE, BPE = :background_potential_energy))
    close(session)
    return values
end
an_check = let kx = 2π / params.Lx, kz = π / params.Lz, ω = gravity_frequency(an, kx, kz), y = 0.8
    ψ0 = ρ0 * params.w_check / kx
    state = initial_state(an; θ = θ_rest, ψ = (X, Z) -> ψ0 * sin(kx * X) * sin(kz * Z))
    dt = y / ω
    steps = round(Int, params.gravity_periods * 2π / ω / dt)
    W0, E0, B0, L0 = wave_energy(an, state), exact_energy(an, state), book_integrals(an, state), lorenz_split(state)
    advance!(an, state, dt, steps)
    B, L = book_integrals(an, state), lorenz_split(state)
    (; y, steps, W0, wave = wave_energy(an, state) - W0, exact = exact_energy(an, state) - E0, book = B.K + B.P - B0.K - B0.P,
       K_AE = B.K + L.AE - B0.K - L0.AE, BPE = L.BPE - L0.BPE)
end

# ## (a) FC2D: standing acoustic modes
#
# The uniform fluid at rest, ρ = ρ_rest (1 + ε cos(k_x x) cos(k_z z)), u = w = 0: a standing mode of frequency
# ω = c |k̂|, c² the squared sound speed of the rest state.
fc_sound = FC2D(physics(uniform, fluid_fc))
uniform_rest = (; consvar = (x, z) -> T0, q = (x, z) -> q0)
ρ_uniform = CFCompressible.balanced_density(fc_sound; uniform_rest..., pref = p0)
c² = fluid_fc(:v, :consvar, :q).sound_speed2(1 / ρ0, T0, q0)
function acoustic_state(model, ρ_rest, (kx, kz), shape_x = cos)
    density = copy(ρ_rest)
    x, z = cell_columns(model), cell_heights(model)
    Hx, Hz = CFBoxes.halo_size(model.domain)
    for i in eachindex(x), j in eachindex(z)
        density[Hx + i, Hz + j] *= 1 + params.ε_sound * shape_x(kx * x[i]) * cos(kz * z[j])
    end
    return CFCompressible.initialize(model; density, uniform_rest...)
end

sound = map(params.sound_modes) do ((m, n), ys)
    kx, kz = 2π * m / params.Lx, π * n / params.Lz
    ω = sqrt(c² * (k̂²(kx, fc_sound.dx) + k̂²(kz, fc_sound.dz)))
    runs = map(ys) do y
        dt = y / ω
        steps = round(Int, params.sound_periods * 2π / ω / dt)
        state = acoustic_state(fc_sound, ρ_uniform, (kx, kz))
        E0, B0 = exact_energy(fc_sound, state), book_integrals(fc_sound, state)
        W0 = E0 - exact_energy(fc_sound, initial_state(fc_sound; θ = (x, z) -> T0))
        advance!(fc_sound, state, dt, steps)
        B = book_integrals(fc_sound, state)
        (; y, dt, steps, W0, loss = (exact_energy(fc_sound, state) - E0) / W0, predicted = rk4_energy_factor(y)^steps - 1,
           book = (B.K + B.P - B0.K - B0.P) / W0)
    end
    (; m, n, ω, runs)
end

# ## (a) FC2D at its CFL limit: the shortest acoustic mode
#
# sin(π x / Δx) cos((Mz - 1) π z / Lz), the mode nearest the grid scale (cos(π x/Δx) and cos(Mz π z / Lz) vanish at the
# cell centres), at the time step that `loop` takes with `cfl = 0.9`; its amplitude per step is (E_n / E_0)^(1/2n).
shortest = let model = fc_sound
    kx, kz = π / model.dx, (length(interior_cells(model.domain, 2)) - 1) * π / params.Lz
    ω = sqrt(c² * (k̂²(kx, model.dx) + k̂²(kz, model.dz)))
    state = acoustic_state(model, ρ_uniform, (kx, kz), sin)
    rest_energy = exact_energy(model, initial_state(model; θ = (x, z) -> T0))
    W0 = exact_energy(model, state) - rest_energy
    dt, _ = CFCompressible.Loops.cfl_condition(model, CFTimeSchemes.RungeKutta4(model), state, 0.9, 1.0, 1.0)
    steps = 10
    advance!(model, state, dt, steps; cfl = 0.9)
    W = exact_energy(model, state) - rest_energy
    y = ω * dt
    (; y, y_limit = 0.9 * sqrt(8), factor = (W / W0)^(1 / (2steps)), predicted = sqrt(rk4_energy_factor(y)),
       at_limit = sqrt(rk4_energy_factor(0.9 * sqrt(8))))
end

# ## (b) The cellular flow, on both models
#
# ψ = ψ0 sin(k X) sin(m Z), k = 2π/Lx, m = π/Lz, with ψ0 = ρ0 U / m, and θ = T0 + δθ cos(k x) sin(m z): the buoyancy
# pushes the cells off their steady state. g = 10 m s⁻²; the background θ and q are uniform.
fc_cell = FC2D(physics(stratified, fluid_fc))
cell_state(model) = let k = 2π / params.Lx, m = π / params.Lz, ψ0 = ρ0 * params.U / m
    initial_state(model; θ = (x, z) -> T0 + params.δθ * cos(k * x) * sin(m * z), ψ = (X, Z) -> ψ0 * sin(k * X) * sin(m * Z))
end
fc_cell_dt = CFCompressible.Loops.cfl_condition(fc_cell, CFTimeSchemes.RungeKutta4(fc_cell), cell_state(fc_cell), 0.9, 1.0, 1.0)[1]
cellular = map(((an, params.cell_time_an, params.cell_dt_an), (fc_cell, params.cell_time_fc, fc_cell_dt ./ params.cell_steps_fc))) do (model, duration, dts)
    runs = map(dts) do dt
        steps = round(Int, duration / dt)
        state = cell_state(model)
        E0, B0 = exact_energy(model, state), book_integrals(model, state)
        advance!(model, state, dt, steps)
        B = book_integrals(model, state)
        (; dt, steps, drift = (exact_energy(model, state) - E0) / B0.K, book = (B.K + B.P - B0.K - B0.P) / B0.K)
    end
    (; model = model isa FC2D ? "FC2D" : "AN2D", runs)
end

# ## (c) The round-off floor of the semi-discrete budget
#
# The residual of the energy budget at t = 0 of the cellular state, on three grids, against the scale of its round-off:
# the integral of ∂ₜ(ρP) is a sum of cell values of either sign that cancel against ∂ₜ(ρK) and the boundary fluxes, so
# that its round-off is about eps Σ|∂ₜ(ρP)| ΔV, times the square root of the number of cells for errors of random sign.
roundoff_floor = map(params.floor_grids) do (Mx, Mz)
    map((:an, :fc)) do name
        phys = physics(stratified, name == :an ? fluid_an : fluid_fc; Mx, Mz)
        model = name == :an ? an_model(phys) : FC2D(phys)
        b = book_integrals(model, cell_state(model))
        (; Mx, Mz, name, residual = abs(b.residual), scale = eps() * b.tendency_size * sqrt(Mx * Mz))
    end
end

# ## Results
order(x, y) = let lx = log.(x), ly = log.(y), x̄ = sum(lx) / length(lx), ȳ = sum(ly) / length(ly)
    sum((lx .- x̄) .* (ly .- ȳ)) / sum((lx .- x̄) .^ 2)
end
println("\n(a) relative energy change over the run, measured against RK4's |R(iy)|²ⁿ - 1")
@printf("%-6s %-7s %10s %6s %6s %12s %12s %9s %12s\n", "model", "(m, n)", "ω [s⁻¹]", "y", "steps", "measured", "predicted", "ratio-1", "E/wave")
for (name, set) in (("AN2D", gravity), ("FC2D", sound)), mode in set, r in mode.runs
    @printf("%-6s %-7s %10.4g %6.3f %6d %12.4e %12.4e %9.1e %12.4e\n", name, "($(mode.m), $(mode.n))", mode.ω, r.y, r.steps,
            r.loss, r.predicted, r.loss / r.predicted - 1, name == "AN2D" ? r.exact / r.loss : r.book / r.loss)
end
println("(last column: AN2D, drift of E relative to the loss of wave energy; FC2D, drift of the book's E against the exact energy)")
println("\n(a) AN2D (1, 1), w = $(params.w_check) m s⁻¹, y = $(an_check.y): changes over $(an_check.steps) steps [J m⁻¹]: wave energy $(an_check.wave), exact E $(an_check.exact), book E $(an_check.book), K + AE $(an_check.K_AE), BPE $(an_check.BPE)")
println("(a) shortest acoustic mode at cfl = 0.9: y = $(shortest.y) (limit $(shortest.y_limit)), amplitude per step $(shortest.factor), |R(iy)| = $(shortest.predicted), |R| at the limit = $(shortest.at_limit)")
println("\n(b) cellular flow: drift of E relative to the initial K (book's E alongside)")
for set in cellular, r in set.runs
    @printf("%-6s Δt = %10.4e s  steps %7d  drift %12.4e  book %12.4e\n", set.model, r.dt, r.steps, r.drift, r.book)
end
println("  fitted order AN2D: ", order([r.dt for r in cellular[1].runs], [abs(r.drift) for r in cellular[1].runs]),
        " (FC2D's drifts are at the round-off floor: no order)")
println("\n(c) residual of the semi-discrete budget at t = 0 [W m⁻¹], and the round-off scale eps Σ|∂ₜ(ρP)|ΔV √N")
for grid in roundoff_floor, r in grid
    @printf("%-4s %3d × %-3d  residual %10.3e  scale %10.3e\n", r.name, r.Mx, r.Mz, r.residual, r.scale)
end

# ## Checks
#
# The tolerances:
# - the measured energy carries the round-off of the state: each step rounds the perturbation (θ' for AN2D, ρ' for FC2D)
#   by about an ulp of the full value, so that its relative energy moves by about 2 eps / a per step, with a = θ'/T0
#   or ε the relative amplitude, by at most 10 √N eps / a over N steps of random sign;
# - the nonlinear terms change the loss: by about (k_z ξ)²/10 for the gravity modes (ξ the displacement, measured from
#   w = 1e-3 and 1e-4), bounded by (k_z ξ)²/2; and by O(ε) for the acoustic modes (the cubic terms of the elastic
#   energy), bounded by 10 ε;
# - the book's E carries the round-off of the enthalpies, 10 √N eps M c_p0 T0 over N steps (see exact_diffusion);
# - the slope of (b) is that of RK4's global error, 4, for a nonlinear flow; the fit over a factor 8 in Δt carries the
#   next order, hence ± 0.3;
# - FC2D's drift in (b) comes from its acoustic transient, of energy O(Ma²) of K with Ma = U/c: RK4 cannot remove more;
# - the budget residual (c) is bounded by its round-off scale eps Σ|∂ₜ(ρP)| ΔV √N.
roundoff(steps, a) = 10 * sqrt(steps) * eps() / a
book_floor(steps) = 10 * sqrt(steps) * eps() * ρ0 * params.Lx * params.Lz * Cp0 * T0
θ′_amplitude(mode) = mode.kξ / (π * mode.n / params.Lz) * params.Δθ / params.Lz      # ξ ∂θ/∂z [K]
gravity_bound(mode, r) = mode.kξ^2 / 2 + roundoff(r.steps, θ′_amplitude(mode) / T0) / abs(r.predicted)
sound_bound(r) = 10 * params.ε_sound + roundoff(r.steps, params.ε_sound) / abs(r.predicted)

@testset "N3: energy drift of RK4" begin
    @testset "AN2D gravity mode ($(mode.m), $(mode.n)), y = $(r.y)" for mode in gravity, r in mode.runs
        @test abs(r.loss / r.predicted - 1) < gravity_bound(mode, r)
    end
    @testset "AN2D slope, mode ($(mode.m), $(mode.n))" for mode in gravity
        small = filter(r -> r.y <= 0.4, mode.runs)
        @test abs(order([r.dt for r in small], [-r.loss for r in small]) - order([r.dt for r in small], [-r.predicted for r in small])) < 0.01
    end
    @testset "AN2D exact E against the book's E" begin
        @test abs(an_check.exact - an_check.book) < book_floor(an_check.steps)
    end
    @testset "FC2D acoustic mode ($(mode.m), $(mode.n)), y = $(r.y)" for mode in sound, r in mode.runs
        @test abs(r.loss / r.predicted - 1) < sound_bound(r)
        @test abs(r.book - r.loss) * r.W0 < book_floor(r.steps)
    end
    @testset "FC2D shortest acoustic mode at cfl = 0.9" begin
        @test abs(shortest.factor - shortest.predicted) < 1e-6
        @test abs(shortest.y - shortest.y_limit) < 0.01
    end
    @testset "(b) cellular flow" begin
        an_runs = cellular[1].runs
        @test abs(order([r.dt for r in an_runs], [abs(r.drift) for r in an_runs]) - 4) < 0.3
        @test all(r -> abs(r.drift) < params.U^2 / c², cellular[2].runs)
    end
    @testset "(c) budget residual, $(r.name) $(r.Mx) × $(r.Mz)" for grid in roundoff_floor, r in grid
        @test r.residual < r.scale
    end
end
nothing #hide

# ## Figures
#
# Left: the loss of energy per period of each mode against y = ω Δt, measured (markers) and RK4's 1 - |R(iy)|^(4π/y)
# (line), with its leading term 2π y⁵/72. Right: the drift of E of the cellular flow (AN2D) against Δt, with slope 4.
dir = output_dir(@__DIR__, quick)
let fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "y = ω Δt", ylabel = "energy lost per period",
              title = "(a) linear modes")
    y_fine = 10 .^ range(log10(0.04), log10(1.7); length = 200)
    lines!(ax, y_fine, 1 .- rk4_energy_factor.(y_fine) .^ (2π ./ y_fine); color = :black, label = "1 - |R(iy)|^(2π/y)")
    lines!(ax, y_fine, 2π .* y_fine .^ 5 ./ 72; color = :gray, linestyle = :dash, label = "2π y⁵/72")
    for (name, set, periods, marker) in (("AN2D", gravity, params.gravity_periods, :circle), ("FC2D", sound, params.sound_periods, :xcross))
        for mode in set
            scatter!(ax, [r.y for r in mode.runs], [1 - (1 + r.loss)^(1 / periods) for r in mode.runs]; marker,
                     label = "$name ($(mode.m), $(mode.n))")
        end
    end
    axislegend(ax; position = :rb, labelsize = 10)
    ax = Axis(fig[1, 2]; xscale = log10, yscale = log10, xlabel = "Δt [s]", ylabel = "|ΔE| / K(0)", title = "(b) cellular flow, AN2D")
    runs = cellular[1].runs
    scatter!(ax, [r.dt for r in runs], [abs(r.drift) for r in runs]; label = "measured")
    lines!(ax, [r.dt for r in runs], abs(runs[end].drift) .* ([r.dt for r in runs] ./ runs[end].dt) .^ 4; color = :gray, linestyle = :dash, label = "Δt⁴")
    axislegend(ax; position = :lt)
    save(joinpath(dir, "energy_drift.png"), fig)
    fig                  # the value of the block: the figure, shown on the page when rendered with Literate
end
