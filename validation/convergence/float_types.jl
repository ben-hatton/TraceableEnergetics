# # N3 · Float types (exploratory)
#
# The code is written generic in the float type F of the model (AGENTS.md), but it is designed and tested in Float64.
# This script finds out what works in Float32 and BigFloat: for each type it builds both models with every parameter
# of type F, then goes through the steps of a run one at a time, and records the first that fails, with its error.
# Where a step works, it measures the residual of the semi-discrete energy budget, which should scale with eps(F).
# AN2D is not tried in BigFloat: its Poisson solver uses FFTW, which supports only Float32 and Float64.
#
# It is not part of the test suite and has no checks: its findings are recorded in the N3 section of
# notes/experiments/experiment_plan.md. Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/convergence/float_types.jl
#
# Wall time on 4 threads: about 2 min, almost all of it compilation (each float type compiles the models anew).

include(joinpath(@__DIR__, "..", "..", "tools", "setup.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "experiments.jl"))

using Printf
using TraceableEnergetics, CFAnelastics, CFCompressible
using CFBoxes, CFDiffusionSchemes, ClimFluids, CFTimeSchemes
using CFPlanets: Tank2D
using CookBooks: CookBooks
using MutatingOrNot: void

# ## The steps of a run, in the float type F
#
# The T1 setup (validation/rest_state) on 32 × 16 cells, with the cellular flow of N3 (b) on top of the
# stratification, so that every term of the budget is active: θ = T0 + 1 K z / Lz + 0.1 K cos(k x) sin(m z), uniform q,
# ψ = ψ0 sin(k X) sin(m Z) with a velocity of 1e-2 m s⁻¹, viscosity μ = 1e-3 Pa s, diffusivities 1e-6 m² s⁻¹.
function steps_of_a_run(F)
    T0, q0, ρ0, p0 = F(280), F(0.035), F(1000), F(1e5)
    fluid = NonlinearBinaryFluid(:potential_temperature, (; p0, T0, q0, Cp0 = F(4000), v0 = 1 / ρ0, α_T = F(2e-4),
        α_q = F(0.8), α_p = F(1e-6), M_s = F(3.14038218e-2), R = F(8.31446261815324), α_TT = F(1e-5), γ = F(1e-7)))
    space = Tank2D(Lx = F(1), Lz = F(0.5), g = F(10))
    domain = Box2D(; Mx = 32, Mz = 16, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))
    closed = Wall(tangential = FreeSlip(), tracers = (Flux(zero(F)), Flux(zero(F))))
    ## SIMD (`VectorizedCPU`) works on hardware floats only: BigFloat runs on the plain serial manager
    mgr = F <: BigFloat ? PlainCPU() : VectorizedCPU()
    physics = (; mgr, domain, space, fluid, spatial_scheme = Centred2(), vortex_scheme = VortexEnergyCons(),
        thermoflux_scheme = ThermoFluxConsistent(k_T = F(1e-6), k_q = F(1e-6)), viscosity_scheme = ViscosityScheme(dyn_visc = F(1e-3)),
        boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed))
    k, m = 2 * F(π) / space.Lx, F(π) / space.Lz
    ψ0 = ρ0 * F(1e-2) / m
    θ(x, z) = T0 + z / space.Lz + F(0.1) * cos(k * x) * sin(m * z)
    ψ(X, Z) = ψ0 * sin(k * X) * sin(m * Z)
    pref = p0

    ## the state of θ(x, z) (the fluid carries θ, its conservative variable), of uniform q0, with the perturbation of
    ## mass streamfunction ψ(X, Z), from each model's constructor (FC2D's at the balanced density of each column)
    q_uniform(x, z) = q0
    initial_state(model::AN2D; θ, ψ = (X, Z) -> zero(X)) =
        CFAnelastics.initialize(model; consvar = θ, q = q_uniform, velocity = perturbation_velocity(model, ψ))
    function initial_state(model::FC2D; θ, ψ = (X, Z) -> zero(X))
        density = CFCompressible.balanced_density(model; consvar = θ, q = q_uniform, pref)
        return CFCompressible.initialize(model; density, consvar = θ, q = q_uniform, velocity = perturbation_velocity(model, ψ; density))
    end

    ## the budget residual of a state against the size of the terms that cancel in it, Σ|∂ₜ(ρP)| ΔV [W m⁻¹]
    function residual(model, state)
        dstate, scratch = CFTimeSchemes.tendencies!(void, void, model, state, zero(F))
        session = open(diagnostics(model); state, dstate, scratch, model)
        r = CookBooks.get(session, :integrated_budget_residual)
        size = sum(abs, interior(domain, CookBooks.get(session, :dρP))) * model.dx * model.dz
        close(session)
        return (; residual = r, size)
    end
    ## 20 steps of RK4, and max|w| at the end
    function run20(model, state, loop, dt)
        state = map(copy, state)
        loop(state, model, CFTimeSchemes.RungeKutta4(model), (; Nslice = 1, slice_size = 20 * dt, dt_max = dt * (1 + F(1e-6)), cfl = F(0.9)))
        return maximum(abs, state.w)
    end
    ## the balance of FC2D's rest state θ = T0 + 1 K z / Lz: max|∂ₜw| [m s⁻²], against the resolution of its forcing,
    ## eps(F) c_p0 T0 / Δz (the forcing is a difference of terms of size c_p0 T0, see validation/rest_state)
    function rest_balance(fc)
        rest = initial_state(fc; θ = (x, z) -> T0 + z / space.Lz)
        dstate, _ = CFTimeSchemes.tendencies!(void, void, fc, rest, zero(F))
        return (; dw = maximum(abs, dstate.w[interior_cells(domain, 1), interior_faces(domain, 2)]),
                  resolution = eps(F) * F(4000) * T0 / fc.dz)
    end
    rest_density(fc) = CFCompressible.balanced_density(fc; consvar = θ, q = q_uniform, pref)

    ## the steps of each model, each a function of the results of the earlier ones, run in order until one fails
    chains = (;
        FC2D = ["FC2D(physics)" => r -> (; model = FC2D(physics)),
                "balanced_density" => r -> (; ρ = rest_density(r.model)),
                "initialize" => r -> (; state = initial_state(r.model; θ, ψ)),
                "rest-state balance" => r -> (; balance = rest_balance(r.model)),
                "tendencies! and the budget residual" => r -> residual(r.model, r.state),
                "loop, 20 steps" => r -> (; w = run20(r.model, r.state, CFCompressible.loop, F(5e-4)))],
        AN2D = ["FC2D(physics) and balanced_density, for ρ_R" => r -> (; ρ = rest_density(FC2D(physics))),
                "AN2D(...)" => r -> (; model = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
                    anelastic_reference = AnelasticReference(domain, space, r.ρ[2, 2:end-1]; pref), gauge_offset = zero(F)))),
                "initialize" => r -> (; state = initial_state(r.model; θ, ψ)),
                "tendencies! and the budget residual" => r -> residual(r.model, r.state),
                "loop, 20 steps" => r -> (; w = run20(r.model, r.state, CFAnelastics.loop, F(0.05)))])
    return map(chains) do steps
        results = (;)
        for (name, step) in steps
            try
                results = merge(results, step(results))
            catch err
                ## the first frame of the stack trace in a ClimFlows package or ClimFluids names where it broke
                trace = stacktrace(catch_backtrace())
                frame = findfirst(f -> occursin(r"CF[A-Za-z]+|ClimFluids|TraceableEnergetics", string(f.file)), trace)
                where_ = frame === nothing ? "" : string(trace[frame].file, ":", trace[frame].line)
                return (; failed = name, error = first(sprint(showerror, err), 300), where_, results)
            end
        end
        (; failed = nothing, results)
    end
end

# ## The runs
for F in (Float32, Float64, BigFloat)
    println("\n== $F (eps = $(Float64(eps(F))))")
    for (name, outcome) in pairs(steps_of_a_run(F))
        r = outcome.results
        if outcome.failed !== nothing
            println("$name fails at: ", outcome.failed)
            println("  ", replace(outcome.error, "\n" => "\n  "))
            println("  at ", outcome.where_)
        end
        haskey(r, :residual) && @printf("%s budget residual %.3e W m⁻¹, relative to Σ|∂ₜ(ρP)|ΔV: %.3e = %.2f eps(F)\n", name,
                                        Float64(r.residual), Float64(r.residual / r.size), Float64(abs(r.residual / r.size) / eps(F)))
        haskey(r, :balance) && @printf("%s rest state: max|∂ₜw| = %.3e m s⁻², resolution eps(F) c_p0 T0/Δz = %.3e m s⁻² (g = 10)\n",
                                       name, Float64(r.balance.dw), Float64(r.balance.resolution))
        haskey(r, :w) && println("$name after 20 steps: max|w| = ", Float64(r.w))
    end
end
