# # T1 · Both models stay at rest
#
# This tutorial builds the fully compressible model FC2D (CFCompressible) and the anelastic model AN2D (CFAnelastics)
# from one shared set of physical and numerical choices, explains each of them, and ends with checks, so that it is
# also a smoke test. Both models are started from the same model-independent setup, a fluid at rest on a stable
# stratification, and must stay at rest:
#
# - at t = 0 the momentum tendencies are at round-off, below 100 eps c_p0 T0 / Δ (the Bernoulli function
#   B = h - Π ϑ - μ q is a difference of numbers of size c_p0 T0, differentiated over a cell of size Δ);
# - after 10³ RK4 steps, |u| and |w| are still at round-off;
# - mass, ∫ρϑ dV, ∫ρq dV and the energy E = ∫ρ(K + P) dV are constant to round-off;
# - `tendencies!` allocates 0 bytes per call on a serial manager.
#
# The same steps are then repeated with specific entropy, rather than potential temperature, as the conservative
# variable: setups are independent of the model and of the entropic variable.
#
# Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/rest_state/run.jl                  # 10³ steps per model
#     TE_QUICK=true julia -t 4 --project=. validation/rest_state/run.jl    # 10² steps per model
#
# Wall time: about 80 s for either variant on 4 threads, almost all of it compilation.

include(joinpath(@__DIR__, "..", "..", "tools", "setup.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "experiments.jl"))

using Test, Printf
using TraceableEnergetics, CFAnelastics, CFCompressible
using CFBoxes, CFDiffusionSchemes, ClimFluids, CFTimeSchemes
using CFPlanets: Tank2D
using MutatingOrNot: void

# ## Parameters
#
# One named tuple holds every choice of the run: the grid, the duration and the time step. `quick` selects a shorter run
# (`TE_QUICK=true`). The time step is fixed by `dt_max`, which divides `slice_size`, so that both models take exactly
# `steps` steps of RK4: 5e-4 s is below the acoustic stability limit of FC2D on this grid (about 9e-4 s at `cfl = 0.9`).
quick = quick_run()
#
# The rest state is steady only without diffusion: with insulating walls, heat conducted down the θ gradient piles up
# at the walls, which drives in FC2D a real expansion flow w ≈ α_T k_T ∂θ/∂z (4e-8 m s⁻¹ for k_T = 1e-4 m² s⁻¹), and
# with entropy as the conservative variable ∫ρs grows by the entropy production of the conduction. The heat and salt
# diffusivities are therefore zero here; the diffusion is tested by exact_diffusion (N1) and flux_laws_equilibrium
# (F1). The viscosity is kept, though it does nothing at rest.
params = (; Mx = 32, Mz = 16, steps = quick ? 100 : 1000, dt = 5e-4, slices = 10, cfl = 0.9, k_T = 0.0, k_q = 0.0)

# ## The physical box and the fluid
#
# The tank is the physical space: side lengths Lx and Lz [m], gravity g [m s⁻²], and the height z0 [m] at which the
# geopotential g (z - z0) vanishes (the bottom by default). z is the height above the bottom.
space = Tank2D(Lx = 1.0, Lz = 0.5, g = 10.0)

# Reference values: temperature T0 [K], composition q0 [kg kg⁻¹] and density ρ0 [kg m⁻³].
T0, q0, ρ0 = 280.0, 0.035, 1000.0

# A seawater-like binary fluid of ClimFluids. Its specific volume is
#     v = v0 [1 + α_T (1 + γ (P - p0)) (ϑ - T0) - α_q (q - q0) - α_p (P - p0) + α_TT (ϑ - T0)² / 2],
# so that α_T is the thermal expansion, α_q the haline contraction, α_p the compressibility (the sound speed is
# c = √(v0/α_p) ≈ 31.6 m s⁻¹), α_TT the cabbeling and γ the thermobaricity coefficient. M_s and R set the ideal
# entropy of mixing of the solute, and with it the chemical potential and the barodiffusion. The first argument names
# the conservative variable ϑ that the models carry: `:potential_temperature` or `:entropy`. Every parameter is a
# Float64, the float type of the models.
fluid_params = (; p0 = 1e5,        # reference pressure [Pa]
    T0, q0,
    Cp0  = 4000.0,                 # heat capacity at p0 [J kg⁻¹ K⁻¹]
    v0   = 1 / ρ0,                 # specific volume at (p0, T0, q0) [m³ kg⁻¹]
    α_T  = 2e-4,                   # thermal expansion [K⁻¹]
    α_q  = 0.8,                    # haline contraction [(kg/kg)⁻¹]
    α_p  = 1e-6,                   # compressibility [Pa⁻¹]
    M_s  = 3.14038218e-2,          # molar mass of the solute [kg mol⁻¹]
    R    = 8.31446261815324,       # gas constant [J K⁻¹ mol⁻¹]
    α_TT = 1e-5,                   # cabbeling [K⁻²]
    γ    = 1e-7)                   # thermobaricity [Pa⁻¹]

# ## The models
#
# The choices shared by the two models, one per line:
#
# | Choice | Options in the code | Here |
# | --- | --- | --- |
# | Topology | (Periodic, Bounded), (Bounded, Bounded); AN2D needs bounded z | (Periodic, Bounded) |
# | Tangential wall | FreeSlip, NoStress, NoSlip, TangentialVelocity(f), Stress(f) | FreeSlip |
# | Tracer wall | Flux(f), Value(f), HeatFlux(f) for consvar | Flux(0) |
# | Vortex force | VortexEnergyCons, VortexEnstrophyCons, VortexEnergyEnstrophyCons | VortexEnergyCons |
# | Tracer fluxes | ThermoFluxConsistent, ThermoFluxDowngradient | ThermoFluxConsistent |
# | AN forcing | ThermodynamicForcing, ConsistentBuoyancy, LegacyBuoyancy | ThermodynamicForcing |
# | Time scheme | RungeKutta4, KinnmarkGray (5 stages, order 2 or 3) | RungeKutta4 |
#
# AN2D also needs a reference density ρ_R(z), with the pressure p_R(z) in hydrostatic balance with it,
# ∂p_R/∂z = -g ρ_R. It is taken here from FC2D: the density of FC2D's rest state, a column in discrete hydrostatic
# balance with the rest profiles, so that both models start from the same densities.
function build_models(fluid, (; Mx, Mz, k_T, k_q); θ_rest, q_rest, pref = 1e5)
    ## the grid: Mx × Mz cells, one halo cell on each side, periodic in x and bounded by walls in z
    domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))
    ## closed walls: free slip, no flux of ϑ or q through them; tracer conditions are positional, (consvar, q)
    closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
    physics = (;
        mgr = VectorizedCPU(),                                   # serial, vectorised loops (tSIMD() for threads)
        domain, space, fluid,
        spatial_scheme = Centred2(),                             # centred, second-order fluxes on the C-grid
        vortex_scheme = VortexEnergyCons(),                      # vortex force (ζ + f) k × u, conserving energy
        thermoflux_scheme = ThermoFluxConsistent(; k_T, k_q),   # heat and salt diffusivities [m² s⁻¹]
        viscosity_scheme = ViscosityScheme(dyn_visc = 1e-3),     # dynamic viscosity μ [Pa s]
        boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed))
    fc = FC2D(physics)
    ## FC2D's rest density: each column in discrete hydrostatic balance with θ_rest, q_rest, with pressure pref at
    ## the height z0 of the geopotential origin; it is horizontally uniform, so one interior column is ρ_R(z)
    ρ_rest = CFCompressible.balanced_density(fc; consvar = consvar_from_theta(fluid, θ_rest, q_rest), q = q_rest, pref)
    Hx, Hz = CFBoxes.halo_size(domain)
    ρ_column = ρ_rest[Hx + 1, Hz + 1:end - Hz]                  # interior cells of the first column, from the bottom
    ## AN2D: the same physics, with the momentum forcing written in thermodynamic form, the reference state
    ## (ρ_R, p_R) with p_R = pref at z0, and the constant of the kinematic pressure (which changes no tendency)
    an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
               anelastic_reference = AnelasticReference(domain, space, ρ_column; pref), gauge_offset = 0.0))
    return (; an, fc, pref)
end

# ## The setup
#
# The rest state, given in potential temperature θ and composition q, independently of the model: θ increases by
# 1 K from the bottom to the top (N² = g α_T ∂θ/∂z = 4e-3 s⁻²), q is uniform. `setup` converts θ into the conservative
# variable of the fluid (`consvar_from_theta`); each model's constructor (`CFAnelastics.initialize`, `CFCompressible.initialize`) builds its
# state from it, FC2D's at the balanced density of each column.
θ_rest(x, z) = T0 + 1.0 * z / space.Lz
q_rest(x, z) = q0

# ## The checks
#
# Every check runs on one model: the tendencies at t = 0, the run, and the integrals. The run uses `loop` with an
# `IntegralSeries` output, which keeps the integrals over the box at t = 0 and at the end of each slice.
function check_rest(model, state)
    (; domain, dx, dz) = model
    tend!(dstate, scratch) = CFTimeSchemes.tendencies!(dstate, scratch, model, state, 0.0)
    ## tendencies at t = 0, with fresh storage, then a second call reusing it: the second allocates nothing
    dstate, scratch = tend!(void, void)
    allocated = (tend!(dstate, scratch); @allocated tend!(dstate, scratch))
    ## round-off of the momentum tendencies: 100 eps c_p0 T0 / Δ [m s⁻²]
    bound = 100 * eps() * fluid_params.Cp0 * T0 / min(dx, dz)
    u_faces = (interior_faces(domain, 1), interior_cells(domain, 2))    # u-faces, walls included in bounded x
    w_faces = (interior_cells(domain, 1), interior_faces(domain, 2))    # w-faces, the wall faces included
    du_max = max(maximum(abs, dstate.u[u_faces...]), maximum(abs, dstate.w[w_faces...]))
    ## the run: `steps` steps of RK4 of length dt, in `slices` slices, with the integrals at each slice end
    (; steps, dt, slices, cfl) = params
    series = IntegralSeries(model, (:density, :ρconsvar, :ρq, :integrated_kinetic_energy, :integrated_potential_energy))
    book = diagnostics(model)
    loop = model isa FC2D ? CFCompressible.loop : CFAnelastics.loop
    loop(state, model, CFTimeSchemes.RungeKutta4(model), (; Nslice = slices, slice_size = steps * dt / slices, dt_max = dt, cfl);
         outputs = Outputs(series), book)
    ## largest velocity after the run [m s⁻¹], against the velocity that a tendency of size `bound` would build over the
    ## whole run, bound × steps × dt
    velocity = max(maximum(abs, state.u[u_faces...]), maximum(abs, state.w[w_faces...]))
    ## relative drifts of the integrals over the run
    drift(values) = maximum(abs, values .- values[1]) / abs(values[1])
    E = series.values[:integrated_kinetic_energy] .+ series.values[:integrated_potential_energy]
    return (; du_max, bound, allocated, velocity, velocity_bound = bound * steps * dt,
            mass = drift(series.values[:density]), consvar = drift(series.values[:ρconsvar]),
            composition = drift(series.values[:ρq]), energy = drift(E))
end

# The integrals are sums of N = Mx Mz cells, each changed at round-off at each step: their relative drift stays below
# 10 N eps per step at most, a loose bound that a growing error would break by orders of magnitude.
drift_bound(steps) = 10 * params.Mx * params.Mz * eps() * steps

results = Dict{String, Any}()
for consvar in (:potential_temperature, :entropy)
    fluid = NonlinearBinaryFluid(consvar, fluid_params)
    (; an, fc, pref) = build_models(fluid, params; θ_rest, q_rest)
    ## the same fields for both models: they share their fluid, domain and space
    ## the conservative variable of θ_rest: θ itself, or the entropy
    consvar_rest = consvar_from_theta(fluid, θ_rest, q_rest)
    results["AN2D, $consvar"] = check_rest(an, CFAnelastics.initialize(an; consvar = consvar_rest, q = q_rest))
    ## FC2D's state at the balanced density of each column
    density = CFCompressible.balanced_density(fc; consvar = consvar_rest, q = q_rest, pref)
    results["FC2D, $consvar"] = check_rest(fc, CFCompressible.initialize(fc; density, consvar = consvar_rest, q = q_rest))
end

# ## Results
println("\nmeasured against expected, $(params.steps) steps of RK4 with Δt = $(params.dt) s")
@printf("%-30s %10s %10s %10s %10s %10s %10s %10s %6s\n", "model, consvar", "max|du|", "bound", "max|u|", "bound",
        "mass", "∫ρϑ", "E", "bytes")
println("(max|du| [m s⁻²] and max|u| [m s⁻¹] against their bounds; relative drifts of mass, ∫ρϑ dV and E; bytes per call of tendencies!)")
for (key, r) in sort(collect(results); by = first)
    @printf("%-30s %10.2e %10.2e %10.2e %10.2e %10.2e %10.2e %10.2e %6d\n", key, r.du_max, r.bound, r.velocity,
            r.velocity_bound, r.mass, r.consvar, r.energy, r.allocated)
end
println("drift bound of the integrals: ", drift_bound(params.steps))

@testset "T1: both models at rest" begin
    @testset "$key" for (key, r) in sort(collect(results); by = first)
        @test r.du_max < r.bound
        @test r.velocity < r.velocity_bound
        @test r.mass < drift_bound(params.steps)
        @test r.consvar < drift_bound(params.steps)
        @test r.composition < drift_bound(params.steps)
        @test r.energy < drift_bound(params.steps)
        @test r.allocated == 0
    end
end
nothing #hide
