# # T4 · The FC2D rest state as the reference profile of AN2D
#
# AN2D is posed about a reference density ρ_R(z), with the pressure p_R(z) in hydrostatic balance with it,
# ∂p_R/∂z = -g ρ_R. Every comparison of AN2D with FC2D depends on taking ρ_R from FC2D consistently: a mismatch shows up
# as spurious initial available compressible energy, or as differences between the models that do not shrink with the
# sound speed. This tutorial builds ρ_R in three ways from FC2D:
#
# - (a) the density of FC2D's rest state: each column in discrete hydrostatic balance with the rest profiles θ(z), q(z);
# - (b) a relaxed FC2D state: the rest state of (a), stirred, then left to come to rest under a large viscosity, and its
#   density averaged over x;
# - (c) the Lorenz reference state of an FC2D state: the rearrangement of its parcels of least energy, of density
#   ρ_* = 1/v_*(z) and pressure P_*(z), so that AN2D is posed about the minimum-energy state.
#
# and checks, for the rest state:
#
# 1. the FC2D rest state stays at rest to round-off over 10³ steps;
# 2. the background buoyancy of AN2D, b = g (ρ_R v(p_R, ϑ, q) - 1), vanishes to O(Δz²): FC2D balances the discrete
#    thermodynamic forcing, while AN2D integrates ∂p_R/∂z = -g ρ_R by the trapezoidal rule, so the two pressures
#    differ at O(Δz²);
# 3. the difference of the pressures P_FC(z) - p_R(z) per level is O(Δz²);
# 4. the potential energies ∫ρ P dV of the two models agree to O(Δz²), since P_AN is P_FC with (ρ, P) → (ρ_R, p_R).
#
# Check 4 turns out stronger than O(Δz²): at a fixed density, P = h - p/ρ is stationary in the pressure,
# ∂P/∂p = v - 1/ρ = 0, so the O(Δz²) difference of the pressures changes P only at second order, by
# (∂v/∂p) Δp²/2 ≈ α_p v Δp²/2 ≈ 1e-17 J kg⁻¹, far below the round-off of P. The two potential energies agree to
# round-off.
#
# This residual is horizontally uniform, so the pressure of AN2D absorbs it and nothing moves. (2)-(4) are measured on
# 16, 32 and 64 levels and their order fitted. For the routes, (c) of the rest state is the rest state itself, and (b)
# should be the Lorenz reference state (c) of the stirred state, to within the energy dissipated during the
# relaxation and the numerical mixing of the stirring (the stirring sets only velocities, so its parcels are those
# of the rest state).
#
# References: reference states for anelastic models,
# [Bannon 1996](https://doi.org/10.1175/1520-0469%281996%29053%3C3618:OTAAFA%3E2.0.CO;2); why the reference profile matters
# for energy conservation, [Brown, Vasil & Zweibel 2012](https://doi.org/10.1088/0004-637X/756/2/109); the Lorenz
# reference state, [Winters et al. 1995](https://doi.org/10.1017/S002211209500125X).
#
# Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/reference_state/run.jl
#     TE_QUICK=true julia -t 4 --project=. validation/reference_state/run.jl
#
# Wall time on 4 threads: about 2.5 min (quick, 8-32 levels) and 4 min (full, 8-128 levels), compilation included.

include(joinpath(@__DIR__, "..", "..", "tools", "setup.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "experiments.jl"))

using Test, Printf
using TraceableEnergetics, CFAnelastics, CFCompressible
using CFBoxes, CFDiffusionSchemes, ClimFluids, CFTimeSchemes
using CFPlanets: Tank2D
using CookBooks: CookBooks
using MutatingOrNot: void

# ## Parameters
#
# The levels of the convergence study (on 4 columns: the rest state is horizontally uniform), the steps of the rest run (check 1), and the relaxation of route (b): a
# viscosity μ = 50 Pa s damps the gravest acoustic mode at about (2/3)(μ/ρ0)(π/Lz)² ≈ 1.3 s⁻¹ while keeping the
# viscous stability limit below the acoustic one, and the stirring has velocities of about 1e-2 m s⁻¹.
quick = quick_run()
params = (; levels = quick ? (8, 16, 32) : (8, 16, 32, 64, 128), steps = quick ? 100 : 1000, dt = 5e-4, cfl = 0.9,
          μ_relax = 50.0, stirring = 1e-2, relax_slice = 0.5, relax_slices = quick ? 4 : 12, K_tolerance = 1e-7)

# ## The box, the fluid and the rest profiles (see validation/rest_state for each choice)
space = Tank2D(Lx = 1.0, Lz = 0.5, g = 10.0)
T0, q0, ρ0, pref = 280.0, 0.035, 1000.0, 1e5
fluid = NonlinearBinaryFluid(:potential_temperature, (; p0 = 1e5, T0, q0, Cp0 = 4000.0, v0 = 1 / ρ0, α_T = 2e-4,
    α_q = 0.8, α_p = 1e-6, M_s = 3.14038218e-2, R = 8.31446261815324, α_TT = 1e-5, γ = 1e-7))
# a stable rest state, θ increasing by 1 K and q decreasing by 2e-3 from the bottom to the top
θ_rest(x, z) = T0 + 1.0 * z / space.Lz
q_rest(x, z) = q0 - 0.002 * z / space.Lz

# FC2D on Mx × Mz cells, closed by free-slip insulating walls at the bottom and top, without heat or salt diffusion (a
# stratified rest state between insulating walls is steady only without diffusion)
function fc_model(Mz; Mx = 2Mz, μ = 1e-3)
    domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))
    closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
    physics = (; mgr = VectorizedCPU(), domain, space, fluid, spatial_scheme = Centred2(), vortex_scheme = VortexEnergyCons(),
        thermoflux_scheme = ThermoFluxConsistent(k_T = 0.0, k_q = 0.0), viscosity_scheme = ViscosityScheme(dyn_visc = μ),
        boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed))
    return FC2D(physics), physics
end
# AN2D with the same physics, about the reference density ρ_column (the interior cells of a column, from the bottom)
# with pressure p_bottom at the height z0 of the geopotential origin
an_model(physics, ρ_column, p_bottom) = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
    anelastic_reference = AnelasticReference(physics.domain, space, ρ_column; pref = p_bottom), gauge_offset = 0.0))

# the interior cells of the first column of a cell array, from the bottom, and the x-mean of the interior per level
interior_column(model, a) = interior(model.domain, a)[1, :]
# the interior levels of a profile on the cell centres of the z axis, halo included (e.g. p_R)
interior_levels(model, v) = let Hz = CFBoxes.halo_size(model.domain)[2]; v[Hz + 1:end - Hz] end
level_mean(model, a) = vec(sum(interior(model.domain, a); dims = 1)) ./ size(interior(model.domain, a), 1)

# the diagnostics of a state: tendencies first, then a session of the book
function diagnose(model, state, names)
    dstate, scratch = CFTimeSchemes.tendencies!(void, void, model, state, 0.0)
    session = open(diagnostics(model); state, dstate, scratch, model)
    values = map(name -> copy(CookBooks.get(session, name)), names)
    close(session)
    return values
end

# ## Route (c): the Lorenz reference state of an FC2D state
#
# ρ_* = 1/v_* at the cell centres, with v_* = -g/∂_z P_* from the profile P_*(z) of the reference state (a monotone
# cubic through the pressures of the slot edges), and p_R anchored to P_*(z0), the reference state's own pressure at z0.
# For a stable rest state, the reference state is the state itself up to O(Δz²) conventions: P_* at a cell centre
# is the cubic between the edges, which differs from the pressure at mid-mass by about g Δz² ∂_zρ/8, and FC2D anchors
# pref at z0 by linear extrapolation of its cell-centre pressures, while P_*(z0) is the weight of the column.
# ρ_* = 1/v_* at the cell centres, and p_R anchored to P_*(z0), the reference state's own pressure at z0
function route_c(model, state)
    lorenz = CompressibleLorenzReference(model, ExactRearrangement())
    reference_state!(lorenz, model, state)
    Hz = CFBoxes.halo_size(model.domain)[2]
    ρ_star = 1 ./ lorenz.v_star[Hz + 1:end - Hz]
    p_star = TraceableEnergetics.hermite(lorenz.pressure, space.z0)[1]
    return ρ_star, p_star
end
# the background buoyancy max|b| of AN2D about the reference (ρ_column, p_bottom), for the rest state of `physics`
function background_buoyancy(physics, ρ_column, p_bottom)
    an = an_model(physics, ρ_column, p_bottom)
    b, = diagnose(an, CFAnelastics.initialize(an; consvar = θ_rest, q = q_rest), (:reference_buoyancy,))
    return maximum(abs, interior(an.domain, b))
end

# ## Route (a): the rest density of FC2D, and checks 2-4 on each grid, with the buoyancy about route (c)
function route_a(Mz)
    fc, physics = fc_model(Mz; Mx = 4)
    ρ_rest = CFCompressible.balanced_density(fc; consvar = θ_rest, q = q_rest, pref)   # p = pref at z0, in each column
    an = an_model(physics, interior_column(fc, ρ_rest), pref)
    state_fc = CFCompressible.initialize(fc; density = ρ_rest, consvar = θ_rest, q = q_rest)
    state_an = CFAnelastics.initialize(an; consvar = θ_rest, q = q_rest)
    p_fc, P_fc, e_fc = diagnose(fc, state_fc, (:pressure, :integrated_potential_energy, :potential_energy))
    b_an, P_an, e_an = diagnose(an, state_an, (:reference_buoyancy, :integrated_potential_energy, :potential_energy))
    ρ_star, p_star = route_c(fc, state_fc)
    return (; Mz, fc, an, physics, state_fc, Δz = fc.dz,
            buoyancy = maximum(abs, interior(an.domain, b_an)),                                  # check 2 [m s⁻²]
            pressure = maximum(abs, level_mean(fc, p_fc) .- interior_levels(an, an.reference.p_R)),  # check 3 [Pa]
            energy = abs(P_fc - P_an) / abs(P_fc),                                               # check 4
            energy_cells = maximum(abs, interior(fc.domain, e_fc) .- interior(an.domain, e_an)) / maximum(abs, interior(fc.domain, e_fc)),
            buoyancy_c = background_buoyancy(physics, ρ_star, p_star))                  # check 2, route (c)
end
grids = map(route_a, params.levels)

# the order p of e ∝ Δzᵖ, from a least-squares fit of log e against log Δz
order(Δz, e) = let x = log.(Δz), y = log.(e), x̄ = sum(x) / length(x), ȳ = sum(y) / length(y)
    sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
end
Δz = [g.Δz for g in grids]
orders = map(name -> order(Δz, [getproperty(g, name) for g in grids]), (buoyancy = :buoyancy, pressure = :pressure, buoyancy_c = :buoyancy_c))

# ## Check 1: the FC2D rest state stays at rest, on 16 levels
coarse = only(filter(g -> g.Mz == 16, collect(grids)))
let (; fc, state_fc) = coarse, (; steps, dt, cfl) = params
    global rest_state = map(copy, state_fc)
    CFCompressible.loop(rest_state, fc, CFTimeSchemes.RungeKutta4(fc), (; Nslice = 10, slice_size = steps * dt / 10, dt_max = dt, cfl))
end
rest_velocity = max(maximum(abs, interior(coarse.fc.domain, rest_state.u)), maximum(abs, interior(coarse.fc.domain, rest_state.w)))
# round-off of the momentum tendency, 100 eps c_p0 T0/Δ, integrated over the run
rest_bound = 100 * eps() * 4000.0 * T0 / coarse.Δz * params.steps * params.dt

# ## Route (b): stir the rest state, relax it under a large viscosity, average its density over x
fc_relax, physics_relax = fc_model(16; μ = params.μ_relax)
# the stirring: a random mass streamfunction, of velocity `stirring`, vanishing on the walls
stirred = let ψ = noise(fc_relax; amplitude = params.stirring * ρ0 * space.Lz / 10)
    density = CFCompressible.balanced_density(fc_relax; consvar = θ_rest, q = q_rest, pref)
    CFCompressible.initialize(fc_relax; density, consvar = θ_rest, q = q_rest, velocity = perturbation_velocity(fc_relax, ψ; density))
end
K_stirred, = diagnose(fc_relax, stirred, (:integrated_kinetic_energy,))
relaxed = map(copy, stirred)
K_relaxed = K_stirred
for slice in 1:params.relax_slices
    global K_relaxed
    CFCompressible.loop(relaxed, fc_relax, CFTimeSchemes.RungeKutta4(fc_relax),
                        (; Nslice = 1, slice_size = params.relax_slice, dt_max = params.relax_slice, cfl = params.cfl))
    K_relaxed, = diagnose(fc_relax, relaxed, (:integrated_kinetic_energy,))
    K_relaxed < params.K_tolerance * K_stirred && break
end
ρ_b = level_mean(fc_relax, relaxed.m[:, :, 1])
# its pressure at z0 = 0, the bottom wall: the linear extrapolation of the x-mean pressure of the first two cell centres
p_relaxed, = diagnose(fc_relax, relaxed, (:pressure,))
p_b = let p = level_mean(fc_relax, p_relaxed); (3p[1] - p[2]) / 2 end

# ## Route (c) of the rest state and of the stirred state, on the coarsest grid
ρ_c_rest, p_c_rest = route_c(coarse.fc, coarse.state_fc)
ρ_c_stirred, p_c_stirred = route_c(fc_relax, stirred)
ρ_a_wide = interior_column(fc_relax, CFCompressible.balanced_density(fc_relax; consvar = θ_rest, q = q_rest, pref))
ρ_a = interior_column(coarse.fc, CFCompressible.balanced_density(coarse.fc; consvar = θ_rest, q = q_rest, pref))

relative(a, b) = maximum(abs, a .- b) / maximum(abs, b)
buoyancies = map(((ρ, p),) -> background_buoyancy(coarse.physics, ρ, p),
                 ((ρ_a, pref), (ρ_b, p_b), (ρ_c_rest, p_c_rest), (ρ_c_stirred, p_c_stirred)))

# The round-off floor of FC2D's hydrostatic balance: FC2D balances the thermodynamic form of the forcing, whose terms h,
# Π ϑ and μ q are of size c_p0 T0, so each level can balance only to about ρ0 eps c_p0 T0 [Pa], and the column
# accumulates up to Mz of them. The background buoyancy of AN2D follows, b ≈ g α_p Δp. On these grids the O(Δz²)
# difference stays above it.
pressure_floor(Mz) = Mz * ρ0 * eps() * 4000.0 * T0
buoyancy_floor(Mz) = space.g * 1e-6 * pressure_floor(Mz)

# ## Results
println("\nchecks 2-4 on route (a), per grid")
@printf("%6s %10s %14s %14s %14s %14s %16s\n", "Mz", "Δz [m]", "max|b| [m s⁻²]", "max|ΔP| [Pa]", "Δ∫ρP / ∫ρP", "max|ΔP|/|P|", "max|b|, (c)")
for g in grids
    @printf("%6d %10.3e %14.3e %14.3e %14.3e %14.3e %16.3e\n", round(Int, space.Lz / g.Δz), g.Δz, g.buoyancy, g.pressure,
            g.energy, g.energy_cells, g.buoyancy_c)
end
@printf("round-off floors: pressure Mz ρ0 eps c_p0 T0, buoyancy g α_p times it (e.g. %.1e Pa and %.1e m s⁻² on 128 levels)\n",
        pressure_floor(128), buoyancy_floor(128))
@printf("fitted orders (expected 2): buoyancy %.2f, pressure %.2f, buoyancy about (c) %.2f\n", orders.buoyancy, orders.pressure,
        orders.buoyancy_c)
@printf("check 1: max|u| after %d steps %.2e m s⁻¹ (bound %.2e)\n", params.steps, rest_velocity, rest_bound)
@printf("route (b): K relaxed from %.3e to %.3e J m⁻¹\n", K_stirred, K_relaxed)
@printf("routes, relative max differences of ρ_R: (c) of rest vs (a) %.2e; (b) vs (a) %.2e; (c) of stirred vs (c) of rest %.2e\n",
        relative(ρ_c_rest, ρ_a), relative(ρ_b, ρ_a_wide), relative(ρ_c_stirred, ρ_c_rest))
@printf("routes, p_R(z0) - pref: (b) %.3e Pa, (c) rest %.3e Pa, (c) stirred %.3e Pa\n", p_b - pref, p_c_rest - pref, p_c_stirred - pref)
@printf("background buoyancy max|b| [m s⁻²]: (a) %.2e, (b) %.2e, (c) rest %.2e, (c) stirred %.2e\n",
        buoyancies...)

# ## Checks
#
# - Check 1: round-off, the bound being 100 eps c_p0 T0/Δz integrated over the run.
# - Checks 2 and 3, and the buoyancy about route (c): second order, the fitted order within 2 ± 0.2, and each grid below
#   the larger of 1.5 times the second-order prediction from the coarsest grid and 4 times the round-off floor
#   (`pressure_floor`). This needs the balanced column of FC2D to be solved to the resolution of its floating-point
#   forcing (CFCompressible's `balanced_column` with a bracketed root): a secant that ends on an arbitrary iterate left
#   a residual forcing of up to 1.5e-7 m s⁻², and the differences stopped falling at 1-3e-5 Pa on 64 and 128 levels.
# - Check 4: round-off, 100 eps relative to P, cell by cell and in the integral.
# - Route (b): the kinetic energy has fallen by K_tolerance, and the relaxed density is the rest density (a) to within
#   1e-8: the stirring is a sum of gravity waves, which return the parcels to their rows as they decay, and the viscous
#   heating of the dissipated energy (about 4e-2 J m⁻¹, so ΔT ≈ 2e-8 K) changes ρ by α_T ΔT ≈ 4e-12.
# - Routes (a) and (c) of the rest state differ by the O(Δz²) conventions above: 1e-7 relative bounds the 3.4e-8 measured
#   on 16 levels. The stirring sets only the velocity (the densities and tracers are those of the rest state), so (c) of
#   the stirred state is (c) of the rest state exactly: the Lorenz reference state is that of the parcels, which the
#   relaxation (b) returns to their rows.
@testset "T4: the FC2D rest state as AN2D's reference" begin
    @test rest_velocity < rest_bound
    @test 1.8 < orders.buoyancy < 2.2
    @test 1.8 < orders.pressure < 2.2
    @test 1.8 < orders.buoyancy_c < 2.2
    ## the larger of the second-order prediction from the coarsest grid and the round-off floor
    coarsest = first(grids)
    for g in grids
        @test g.pressure < max(coarsest.pressure * (g.Δz / coarsest.Δz)^2 * 1.5, 4 * pressure_floor(g.Mz))
        @test g.buoyancy < max(coarsest.buoyancy * (g.Δz / coarsest.Δz)^2 * 1.5, 4 * buoyancy_floor(g.Mz))
        @test g.energy < 100 * eps()
        @test g.energy_cells < 100 * eps()
    end
    @test K_relaxed < params.K_tolerance * K_stirred
    @test relative(ρ_b, ρ_a_wide) < 1e-8
    @test relative(ρ_c_rest, ρ_a) < 1e-7
    @test relative(ρ_c_stirred, ρ_c_rest) < 1e-8
end
nothing #hide
