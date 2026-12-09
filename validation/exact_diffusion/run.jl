# # N1 · Exact diffusion of a sine profile, with viscous heating
#
# The diffusion, viscosity and wall operators of both models, checked against exact solutions in a column. With no
# gravity and the pressure p0 everywhere, the temperature is the potential temperature θ, the heat capacity is c_p0
# and the consistent and down-gradient flux laws coincide: each tracer and the velocity obey a linear diffusion
# equation, ∂_t a = κ ∂²_z a. On the C-grid the centred operators see a mode cos(k z) of the cell centres (or sin(k z),
# with walls of fixed value) through the discrete wavenumber
#     k̂² = 4 sin²(k Δz / 2) / Δz²,
# and the walls close the discrete operator so that these modes are exact discrete eigenvectors: zero flux through the
# wall (ghost value equal to the cell value) for cos(k z), k = n π / L_z, and a ghost value of the opposite sign for
# sin(k z). Each step of RK4 multiplies the amplitude of the mode by
#     R(z) = 1 + z + z²/2 + z³/6 + z⁴/24,   z = -κ k̂² Δt,
# so that after n steps it is exactly a(0) R(z)ⁿ, which tends to a(0) exp(-κ k̂² t) for small Δt and to the continuum
# a(0) exp(-κ k² t) at O(k² Δz²).
#
# The three cases:
#
# - (a) θ = T0 + A cos(k z), decaying with the thermal diffusivity k_T;
# - (b) q = q0 + B cos(k z), decaying with the salt diffusivity k_q;
# - (c) u = U cos(k z), decaying with the kinematic viscosity ν = μ/ρ0, whose dissipation ε heats the fluid:
#   ∂_t θ = k_T ∂²_z θ + ε/c_p0 with ε = (ν U² k² / 2)(1 - cos 2kz) exp(-2 ν k² t), so that
#       θ = θ0 + U² / (4 c_p0) (1 - exp(-2 ν k² t)) - ν U² / (4 c_p0) (exp(-2 ν k² t) - exp(-4 k_T k² t)) / (2 k_T - ν) cos(2 k z).
#   The rise of the mean is set by energy conservation alone, c_p0 Δθ̄ = -ΔK̄, with K̄ the mean kinetic energy per
#   unit mass; the amplitude of cos(2 k z) is O(Δz²) away from the continuum.
#
# They are repeated with walls of fixed value (θ = T0, q = q0, no slip) and the modes sin(k z). Expected:
#
# - AN2D, about a uniform reference density ρ0, is linear in these modes: the amplitudes are a(0) R(z)ⁿ to round-off;
# - FC2D carries the density ρ = 1/v(p0, θ, q), which varies with the tracers by α_T A (or α_q B): the flux ρ κ ∂_z a,
#   divided by ρ, is that of the uniform density to O(α_T A), and the expansion flow w ≈ α_T k_T ∂_z θ advects the
#   profile at the same order. FC2D agrees with R(z)ⁿ to O(α_T A);
# - in (c), the mean rise is U²/(4 c_p0) (1 - R(-ν k̂² Δt)²ⁿ) to round-off, and E = ∫ρ (K + P) dV is conserved, up to
#   the O(Δt⁵) error of RK4 on the quadratic energy, far below round-off here.
#
# The mode n = 1 decays slowly against the time step (|z| ≈ 6e-3 for AN2D): R(z)ⁿ and exp(-κ k̂² t) differ by about
# 1e-13 only. The short mode n = Mz/4 (|z| ≈ 0.36 for AN2D, which steps at Δt = 0.1 s) tells them apart: RK4's local
# error z⁵/120 is 5e-5 per step. FC2D steps at the acoustic limit, Δt = 5e-4 s, so that R(z)ⁿ ≈ exp(-κ k̂² t) for it.
#
# g is 1e-6 m s⁻², not 0: at g = 0, `balanced_density` returns a uniform column, because its root finder starts from
# two equal densities ρ and ρ (1 + g Δz / c²), so that FC2D would start out of pressure balance. With g = 1e-6, the
# hydrostatic pressure differs from p0 by ρ0 g L_z = 5e-4 Pa, and the barodiffusion of q, Γ ∂_z p, is negligible.
#
# References: verification against exact solutions, [Roache 2002](https://doi.org/10.1115/1.1436090) and
# [Oberkampf & Roy 2010](https://doi.org/10.1017/CBO9780511760396).
#
# Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/exact_diffusion/run.jl                  # t = 10 s
#     TE_QUICK=true julia -t 4 --project=. validation/exact_diffusion/run.jl    # t = 2 s
#
# Wall time on 4 threads: about 2 min for either variant, mostly compilation.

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
# A column of Mx × Mz cells; the columns are identical, so Mx = 4 is enough, and Lx = 1 m makes the x spacing large,
# so that the time-step limits come from the z spacing alone. The diffusivities are large (k_T = 1.5e-3 m² s⁻¹,
# k_q = 1e-3 m² s⁻¹, ν = 1e-3 m² s⁻¹), so that the mode n = 1, k = π / L_z, decays by about half in 10 s; they differ,
# so that each case shows its own. The time steps are fixed through `dt_max` (a divisor of the slice length): AN2D
# at 0.1 s, under its diffusive limit 0.9 √8 / (4 max(4ν/3, k_T, k_q)(1/Δx² + 1/Δz²)) ≈ 0.103 s, FC2D at 5e-4 s,
# under its acoustic limit ≈ 6.2e-4 s. The amplitudes are small enough for FC2D's departure from linearity, α_T A and
# α_q B, to stay small: A = 0.1 K, B = 1e-3, U = 0.1 m s⁻¹.
quick = quick_run()
params = (; Mx = 4, Mz = 32, Lx = 1.0, Lz = 0.5, g = 1e-6, k_T = 1.5e-3, k_q = 1e-3, μ = 1.0,
          A = 0.1, B = 1e-3, U = 0.1, duration = quick ? 2.0 : 10.0, short_duration = 1.0, slices = 10,
          dt_an = 0.1, dt_fc = 5e-4, cfl = 0.9)

# ## The box, the fluid and the models (see validation/rest_state for each choice)
space = Tank2D(Lx = params.Lx, Lz = params.Lz, g = params.g)
T0, q0, ρ0, p0 = 280.0, 0.035, 1000.0, 1e5
fluid_params = (; p0, T0, q0, Cp0 = 4000.0, v0 = 1 / ρ0, α_T = 2e-4, α_q = 0.8, α_p = 1e-6, M_s = 3.14038218e-2,
                R = 8.31446261815324, α_TT = 1e-5, γ = 1e-7)
fluid = NonlinearBinaryFluid(:potential_temperature, fluid_params)
ν = params.μ / ρ0                      # kinematic viscosity [m² s⁻¹]

# The two kinds of wall: insulating, impermeable to salt and free of stress (the modes cos(k z)), or at fixed
# temperature T0 and composition q0, without slip (the modes sin(k z)).
walls = (; cos = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0))),
           sin = Wall(tangential = NoSlip(), tracers = (Value(T0), Value(q0))))

# Both models on the column, with the consistent flux laws (which return the viscous dissipation as heat: the
# down-gradient laws do not). AN2D is posed about the uniform reference density ρ0 with pressure p0 at the bottom (z0 = 0).
function column_models(wall)
    (; Mx, Mz, k_T, k_q, μ) = params
    domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))
    physics = (; mgr = VectorizedCPU(), domain, space, fluid, spatial_scheme = Centred2(), vortex_scheme = VortexEnergyCons(),
        thermoflux_scheme = ThermoFluxConsistent(; k_T, k_q), viscosity_scheme = ViscosityScheme(dyn_visc = μ),
        boundary_conditions = BoxBoundaryConditions(domain; bottom = wall, top = wall))
    fc = FC2D(physics)
    an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
               anelastic_reference = AnelasticReference(domain, space, fill(ρ0, Mz); pref = p0), gauge_offset = 0.0))
    return (; an, fc)
end

# ## Modes, projections and the exact solutions
#
# The heights of the cell centres, the discrete wavenumber and RK4's factor for one step.
dz = params.Lz / params.Mz
z_cells = ((1:params.Mz) .- 0.5) .* dz
k̂²(k) = 4 * sin(k * dz / 2)^2 / dz^2
rk4_factor(z) = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24

# The x-means of θ, q (cells) and u (u-faces) per level. FC2D carries (ρ, ρθ, ρq); AN2D carries (ρ_R θ, ρ_R q), with ρ_R(z)
# a profile on the cells of the z axis (halo included).
function profiles(model::FC2D, (; m, u))
    (; domain) = model
    ρ, ρθ, ρq = (interior(domain, view(m, :, :, c)) for c in 1:3)
    return (; θ = level_mean(ρθ ./ ρ), θ_mass = sum(ρθ) / sum(ρ), q = level_mean(ρq ./ ρ), u = level_mean(u[interior_faces(domain, 1), interior_cells(domain, 2)]))
end
function profiles(model::AN2D, (; m, u))
    (; domain, reference) = model
    ρ_R = reshape(reference.ρ_R[interior_cells(domain, 2)], 1, :)
    ρθ, ρq = (interior(domain, view(m, :, :, c)) for c in 1:2)
    return (; θ = level_mean(ρθ ./ ρ_R), θ_mass = sum(ρθ) / (sum(ρ_R) * size(ρθ, 1)), q = level_mean(ρq ./ ρ_R), u = level_mean(u[interior_faces(domain, 1), interior_cells(domain, 2)]))
end
level_mean(a) = vec(sum(a; dims = 1)) ./ size(a, 1)

# The amplitude of a mode b(z) in a profile f, by the discrete orthogonality of cos(n π z / L_z) and sin(n π z / L_z)
# on the cell centres: Σ f b / Σ b².
project(f, b) = sum(f .* b) / sum(b .^ 2)

# The integrals of a state from the diagnostics book: the tendencies first, then a session of the book.
function integrals(model, state)
    dstate, scratch = CFTimeSchemes.tendencies!(void, void, model, state, 0.0)
    session = open(diagnostics(model); state, dstate, scratch, model)
    K, P = CookBooks.get(session, :integrated_kinetic_energy), CookBooks.get(session, :integrated_potential_energy)
    close(session)
    return K + P
end

# ## The runs
#
# Each run goes slice by slice: one call of `loop` per slice, which takes `slice_size / dt` steps of RK4 of length dt,
# and the profiles and the energy after each slice. The step that `loop` takes is that of its CFL condition: it is
# read back from it, and must be `dt_max`.
function run_column(model, state; duration, dt)
    loop, cfl_condition = model isa FC2D ? (CFCompressible.loop, CFCompressible.Loops.cfl_condition) :
                                           (CFAnelastics.loop, CFAnelastics.cfl_condition)
    scheme = CFTimeSchemes.RungeKutta4(model)
    slice_size = duration / params.slices
    Δt, steps_per_slice = cfl_condition(model, scheme, state, params.cfl, slice_size, dt)
    @assert Δt ≈ dt "the CFL condition, not dt_max, sets the step: $Δt s"
    records = [(; profiles(model, state)..., E = integrals(model, state))]
    for _ in 1:params.slices
        loop(state, model, scheme, (; Nslice = 1, slice_size, dt_max = dt, cfl = params.cfl))
        push!(records, (; profiles(model, state)..., E = integrals(model, state)))
    end
    return (; records, Δt, steps = steps_per_slice .* (0:params.slices), times = slice_size .* (0:params.slices))
end

# The initial state of a case: the rest state with θ, q or u perturbed by a mode, and the run on each model.
function run_case(models, field, n; basis = cos, duration = params.duration)
    k = n * π / params.Lz
    mode(z) = basis(k * z)
    θ(x, z) = T0 + (field == :θ ? params.A * mode(z) : 0.0)
    q(x, z) = q0 + (field == :q ? params.B * mode(z) : 0.0)
    u(z) = field == :u ? params.U * mode(z) : 0.0
    ## the fluid carries θ, its conservative variable
    an_state = CFAnelastics.initialize(models.an; consvar = θ, q, velocity = mean_flow(models.an, u))
    density = CFCompressible.balanced_density(models.fc; consvar = θ, q, pref = p0)
    fc_state = CFCompressible.initialize(models.fc; density, consvar = θ, q, velocity = mean_flow(models.fc, u))
    return (; an = run_column(models.an, an_state; duration, dt = params.dt_an),
              fc = run_column(models.fc, fc_state; duration, dt = params.dt_fc),
              field, n, k, b = mode.(z_cells))
end

# The diffusivity of each field, and the expansion coefficient of the density with it (FC2D only)
diffusivity = (; θ = params.k_T, q = params.k_q, u = ν)

# The amplitudes of a run against the exact discrete solution a(0) R(-κ k̂² Δt)ⁿ, the semi-discrete one
# a(0) exp(-κ k̂² t) and the continuum a(0) exp(-κ k² t): the largest relative deviation over the outputs.
function decay(run, case)
    (; field, k, b) = case
    κ = diffusivity[field]
    mean = field == :θ ? T0 : field == :q ? q0 : 0.0
    a = [project(getproperty(r, field) .- mean, b) for r in run.records]
    exact = a[1] .* rk4_factor(-κ * k̂²(k) * run.Δt) .^ run.steps
    semi = a[1] .* exp.(-κ * k̂²(k) .* run.times)
    continuum = a[1] .* exp.(-κ * k^2 .* run.times)
    deviation(ref) = maximum(abs, a ./ ref .- 1)
    return (; a, times = run.times, exact = deviation(exact), semi = deviation(semi), continuum = deviation(continuum),
            rk4_vs_exp = maximum(abs, exact ./ semi .- 1), steps = run.steps[end], mean, decay = κ * k̂²(k) * run.times[end])
end

# Heating in (c): the rise of the mass-weighted mean θ against the exact discrete one U²/(4 c_p0)(1 - R(-ν k̂² Δt)²ⁿ)
# (absolute, [K]) and the continuum (relative), the cos(2 k z) amplitude of θ at the end against the continuum
# (relative), and the largest change of E (absolute, [J m⁻¹]: per unit length in y).
function heating(run, case)
    (; k) = case
    (; U, k_T) = params
    Cp0 = fluid_params.Cp0
    rise = [r.θ_mass - T0 for r in run.records]
    exact = U^2 / (4Cp0) .* (1 .- rk4_factor(-ν * k̂²(k) * run.Δt) .^ (2 .* run.steps))
    continuum = U^2 / (4Cp0) .* (1 .- exp.(-2ν * k^2 .* run.times))
    θ₂ = project(run.records[end].θ, cos.(2k .* z_cells))
    t = run.times[end]
    θ₂_continuum = -ν * U^2 / (4Cp0) * (exp(-2ν * k^2 * t) - exp(-4k_T * k^2 * t)) / (2k_T - ν)
    E = [r.E for r in run.records]
    return (; rise, times = run.times, profile = run.records[end].θ, steps = run.steps[end],
            exact = maximum(abs, rise .- exact), continuum = maximum(abs, rise[2:end] ./ continuum[2:end] .- 1),
            θ₂ = abs(θ₂ / θ₂_continuum - 1), θ₂_value = θ₂, energy = maximum(abs, E .- E[1]))
end

# ## The cases
#
# Each wall kind on its own pair of models: (a), (b), (c) on the mode n = 1, then θ on the short mode n = Mz/4.
n_short = params.Mz ÷ 4
decays, heat, short = Dict(), Dict(), Dict()
for basis in (cos, sin)
    models = column_models(walls[Symbol(basis)])
    for field in (:θ, :q, :u)
        case = run_case(models, field, 1; basis)
        for name in (:an, :fc)
            decays[(Symbol(basis), field, 1, name)] = decay(case[name], case)
            basis == cos && field == :u && (heat[name] = heating(case[name], case))
        end
    end
    case = run_case(models, :θ, n_short; basis, duration = params.short_duration)
    for name in (:an, :fc)
        decays[(Symbol(basis), :θ, n_short, name)] = decay(case[name], case)
    end
    ## the barodiffusion coefficient Γ [Pa⁻¹] of the flux of q, -ρ k_q (∂q - Γ ∂p), from the tendencies' scratch
    if basis == cos
        uniform = CFAnelastics.initialize(models.an; consvar = (x, z) -> T0, q = (x, z) -> q0)
        _, scratch = CFTimeSchemes.tendencies!(void, void, models.an, uniform, 0.0)
        global Γ = maximum(abs, scratch.thermo.Γ)
    end
end

# ## The bounds
#
# Round-off: the tracers are stored as ρ a, with a ≈ its mean (T0 for θ, q0 for q), and each step rounds them by about
# an ulp of the mean. Over N steps the amplitude of the mode moves by at most 10 N eps max(|mean|, |a(0)|), relative to
# |a(0)|: a loose bound, which a wrong operator breaks by orders of magnitude.
roundoff(r) = 10 * r.steps * eps() * max(abs(r.mean), abs(r.a[1])) / abs(r.a[1])
# Barodiffusion: the flux of q carries -ρ k_q Γ ∂p, with ∂p ≈ -ρ0 g. It relaxes q towards the profile Γ (p - p̄), whose
# range is Γ ρ0 g L_z, so that the amplitude of the mode moves by less than Γ ρ0 g L_z / B.
barodiffusion = Γ * ρ0 * params.g * params.Lz / params.B
# FC2D: the density varies with the tracer by α a (α_T A for θ, α_q B for q), which changes the decay rate by O(α a)
# relative, hence the amplitude by O(α a κ k̂² t), at most twice that; in (c) the heating changes the density by
# α_T U²/(4 c_p0).
expansion(field, r) = field == :θ ? 2 * fluid_params.α_T * params.A * r.decay :
                      field == :q ? 2 * fluid_params.α_q * params.B * r.decay : 2 * fluid_params.α_T * params.U^2 / (4 * fluid_params.Cp0)
bound(walls, field, n, name) = let r = decays[(walls, field, n, name)]
    roundoff(r) + (field == :q ? barodiffusion : 0.0) + (name == :fc ? expansion(field, r) : 0.0)
end
# Heating: the mean rise is exact, up to the round-off of θ ≈ T0, at most an ulp of T0 per step; the continuum is
# off by the relative difference of k̂² and k², (k Δz)²/12, at most twice that; the cos(2 k z) amplitude is off at
# O(Δz²) through k̂² and the average of the dissipation from faces to cells, each at most (2 k Δz)²/8, plus the
# round-off of θ against its size.
# E = ∫ρ (K + P) dV is small (P ≈ -100 J kg⁻¹), but it is a difference of enthalpies h ≈ c_p0 T0: each ulp of the stored
# ρθ ≈ ρ0 T0 moves E by c_p0 eps T0 per unit mass, so that the round-off of E per step is about eps M c_p0 T0, with
# M = ρ0 Lx Lz the mass [kg m⁻¹], not eps |E|. These errors have no trend (FC2D at rest without diffusion drifts by
# ±1e-6 J m⁻¹ in 4000 steps, with a changing sign): they add up as a random walk, bounded here by 10 √N of them.
# For comparison, the kinetic energy turned into heat is ρ0 U²/4 Lx Lz (1 - R²ⁿ) ≈ 0.2-0.6 J m⁻¹.
k1 = π / params.Lz
heat_bounds(h) = (; exact = h.steps * eps() * T0, continuum = (k1 * dz)^2 / 6,
                  θ₂ = (2k1 * dz)^2 / 4 + 10 * eps() * T0 / abs(h.θ₂_value), energy = 10 * sqrt(h.steps) * eps() * ρ0 * params.Lx * params.Lz * fluid_params.Cp0 * T0)

# ## Results
println("\nmode amplitudes: largest relative deviation over the run from R(z)ⁿ (exact discrete), with its bound, and from exp(-κk̂²t) and exp(-κk²t)")
@printf("%-6s %-3s %-3s %-4s %11s %11s %11s %11s\n", "walls", "fld", "n", "mod", "R(z)ⁿ", "bound", "exp(-κk̂²t)", "exp(-κk²t)")
for key in sort(collect(keys(decays)))
    r = decays[key]
    @printf("%-6s %-3s %-3d %-4s %11.2e %11.2e %11.2e %11.2e\n", key..., r.exact, bound(key...), r.semi, r.continuum)
end
println("RK4 against exp(-κk̂²t) on the short mode, predicted from R(z)ⁿ: AN2D ", decays[(:cos, :θ, n_short, :an)].rk4_vs_exp)
println("\nviscous heating (c), measured (bound): |rise - exact| [K], rise/continuum - 1, cos 2kz/continuum - 1, |ΔE| [J m⁻¹]")
for name in (:an, :fc)
    h, b = heat[name], heat_bounds(heat[name])
    @printf("%-4s rise %.6e K: %.2e (%.2e)  %.2e (%.2e)  %.2e (%.2e)  %.2e (%.2e)\n", name, h.rise[end], h.exact, b.exact,
            h.continuum, b.continuum, h.θ₂, b.θ₂, h.energy, b.energy)
end

@testset "N1: exact diffusion" begin
    @testset "$(join(key, ' '))" for key in sort(collect(keys(decays)))
        @test decays[key].exact < bound(key...)
    end
    @testset "RK4 resolved on the short mode, $walls" for walls in (:cos, :sin)
        r = decays[(walls, :θ, n_short, :an)]
        @test r.semi > 100 * r.exact            # exp(-κk̂²t) is visibly wrong, R(z)ⁿ is right
        @test abs(r.semi - r.rk4_vs_exp) < 10 * r.exact
    end
    @testset "viscous heating, $name" for name in (:an, :fc)
        h, b = heat[name], heat_bounds(heat[name])
        @test h.exact < b.exact
        @test h.continuum < b.continuum
        @test h.θ₂ < b.θ₂
        @test h.energy < b.energy
    end
end
nothing #hide

# ## Figures
#
# Left: the short mode on AN2D, the amplitude against exp(-κ k̂² t), measured (markers) and RK4's R(z)ⁿ (line): the
# departure is the time-stepping error, reproduced exactly. Right: θ - T0 at the end of (c) on both models, and the
# continuum solution.
dir = output_dir(@__DIR__, quick)
let fig = Figure(size = (900, 380))
    r = decays[(:cos, :θ, n_short, :an)]
    κk̂² = params.k_T * k̂²(n_short * π / params.Lz)
    ax = Axis(fig[1, 1]; xlabel = "t [s]", ylabel = "a(t) / (a(0) exp(-κk̂²t)) - 1", title = "AN2D, n = $n_short, Δt = $(params.dt_an) s")
    t_fine = range(0, r.times[end]; length = 200)
    lines!(ax, t_fine, (rk4_factor(-κk̂² * params.dt_an) * exp(κk̂² * params.dt_an)) .^ (t_fine ./ params.dt_an) .- 1; label = "R(z)ⁿ")
    scatter!(ax, r.times, r.a ./ (r.a[1] .* exp.(-κk̂² .* r.times)) .- 1; label = "measured")
    axislegend(ax; position = :lt)
    ax = Axis(fig[1, 2]; xlabel = "θ - T0 [K]", ylabel = "z [m]", title = "viscous heating, t = $(params.duration) s")
    t, (; U, k_T) = params.duration, params
    Cp0 = fluid_params.Cp0
    θ_continuum(z) = U^2 / (4Cp0) * (1 - exp(-2ν * k1^2 * t)) -
                     ν * U^2 / (4Cp0) * (exp(-2ν * k1^2 * t) - exp(-4k_T * k1^2 * t)) / (2k_T - ν) * cos(2k1 * z)
    z_fine = range(0, params.Lz; length = 200)
    lines!(ax, θ_continuum.(z_fine), z_fine; color = :black, label = "continuum")
    scatter!(ax, heat[:an].profile .- T0, z_cells; label = "AN2D")
    scatter!(ax, heat[:fc].profile .- T0, z_cells; marker = :xcross, label = "FC2D")
    axislegend(ax; position = :rb)
    save(joinpath(dir, "exact_diffusion.png"), fig)
    fig                  # the value of the block: the figure, shown on the page when rendered with Literate
end
