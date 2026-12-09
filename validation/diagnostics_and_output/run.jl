# # T2, T3 · Diagnostics and outputs
#
# This study checks the pieces a user needs to look at a run: the diagnostics, those of one's own, and the outputs.
# Both models run a warm bubble rising in a stratified tank (the setup of the gallery's rising_bubble, with a stable
# background), and the script checks:
#
# - T2, diagnostics: the integral ∫ρK dV of the book equals a sum written directly from the state; four diagnostics of
#   one's own (`entry`), the squared buoyancy frequency N² and the gradient Richardson number Ri = N²/S² on the
#   w-faces, the amplitude of a horizontal Fourier mode of w, and the Courant number of the next slice, allocate
#   nothing after their first call; N² equals that of tools/stratification.jl on a column;
# - T3, outputs: an `IntegralSeries` sampled every 5 ms (finer than the sound of FC2D) and `Thinned` field files
#   every 0.1 s agree at their common times, bitwise; the NetCDF file reads in Python (xarray), with its staggered
#   dimensions and halo understood from the coordinates alone; a run saved halfway (the state in JLD2), reloaded and
#   continued equals the uninterrupted run bitwise, on a serial manager;
# - figures from the files: the budget residual relative to the dissipation on a log axis, a Hovmöller diagram of the
#   horizontal mean of θ, spectra of w, and the integral of ρK sampled finely and coarsely.
#
# The Python check needs a Python with xarray and netCDF4: `TE_PYTHON` names it (default `python3`); without one the
# check is skipped, and reported as such.
#
# Run it from the TraceableEnergetics folder with
#
#     julia -t 4 --project=. validation/diagnostics_and_output/run.jl                  # 48 × 96 cells, 20 s
#     TE_QUICK=true julia -t 4 --project=. validation/diagnostics_and_output/run.jl    # 24 × 48 cells, 2 s
#     TE_PYTHON=~/miniforge3/envs/ocean/bin/python julia -t 4 --project=. validation/diagnostics_and_output/run.jl
#
# Wall time on 4 threads: about 3.5 minutes with quick = true, 5 minutes with quick = false, half of it compiling.

include(joinpath(@__DIR__, "..", "..", "tools", "setup.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "experiments.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "stratification.jl"))

using Test, Printf
using TraceableEnergetics, CFAnelastics, CFCompressible
using CFBoxes, CFDiffusionSchemes, ClimFluids, CFTimeSchemes
using CFPlanets: Tank2D
using LoopManagers: VectorizedCPU
using MutatingOrNot: void
using CookBooks, JLD2, CairoMakie

# ## Parameters
#
# The grid, the run, the output intervals and the restart. FC2D's sound crosses the tank (c ≈ 31.6 m s⁻¹) in
# Lx/c ≈ 16 ms: the series of integrals is sampled every 5 ms, the field files every 0.1 s (`Thinned`, one output in
# 20). The restart runs `restart_slices` slices, saves the state, and runs as many again; the manager is serial
# (`VectorizedCPU`, one thread), for which the runs are deterministic.
quick = quick_run()
params = (; Mx = quick ? 24 : 48, Mz = quick ? 48 : 96, duration = quick ? 2.0 : 20.0,
          series_interval = 0.005, field_every = 20, restart_slices = quick ? 5 : 20, restart_slice = 0.05,
          dt_max = 0.05, cfl = 0.9, ν = 2e-5, python = get(ENV, "TE_PYTHON", "python3"))
dir = output_dir(@__DIR__, quick)

# ## The fluid, the tank and the models
#
# The seawater-like fluid of the examples, with every parameter written out.
T0, q0, ρ0, p0 = 280.0, 0.035, 1000.0, 1e5
fluid = NonlinearBinaryFluid(:potential_temperature, (;
    p0, T0, q0,
    Cp0  = 4000.0,                 # heat capacity [J kg⁻¹ K⁻¹]
    v0   = 1 / ρ0,                 # specific volume [m³ kg⁻¹]
    α_T  = 2e-4,                   # thermal expansion [K⁻¹]
    α_q  = 0.8,                    # haline contraction [(kg/kg)⁻¹]
    α_p  = 1e-6,                   # compressibility [Pa⁻¹]
    M_s  = 3.14038218e-2,          # molar mass of the solute [kg mol⁻¹]
    R    = 8.31446261815324,       # gas constant [J K⁻¹ mol⁻¹]
    α_TT = 1e-5,                   # cabbeling [K⁻²]
    γ    = 1e-7))                  # thermobaricity [Pa⁻¹]

# A tank 0.5 m wide and 1 m tall, closed by free-slip, insulating walls on all four sides.
space = Tank2D(Lx = 0.5, Lz = 1.0, g = 10.0)
domain = Box2D(Mx = params.Mx, Mz = params.Mz, Hx = 1, Hz = 1, boundary = (Bounded, Bounded))
closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; left = closed, right = closed, bottom = closed, top = closed)

# The initial state: θ rises by 4 K from the bottom to the top (N² ≈ 8 × 10⁻³ s⁻²), and a bubble 5 K warmer than its
# surroundings, of radius 8 cm with a cos² edge, sits 20 cm above the bottom; q is uniform.
Δθ_background, Δθ, r, z_bubble = 4.0, 5.0, 0.08, 0.2
θ_background(x, z) = T0 + Δθ_background * z / space.Lz
θ(x, z) = θ_background(x, z) + Δθ * cos(π / 2 * min(hypot(x - space.Lx / 2, z - z_bubble) / r, 1))^2
q(x, z) = q0

# FC2D, and AN2D about the density of FC2D's rest state on the background (a column in discrete hydrostatic balance).
ν = κ = params.ν
physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(), vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = κ, k_q = κ),
    viscosity_scheme = ViscosityScheme(dyn_visc = ρ0 * ν))
fc = FC2D(physics)
Hx, Hz = CFBoxes.halo_size(domain)
ρ_column = CFCompressible.balanced_density(fc; consvar = θ_background, q, pref = p0)[Hx + 1, Hz + 1:end - Hz]
an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
          anelastic_reference = AnelasticReference(domain, space, ρ_column; pref = p0), gauge_offset = 0.0))

initial_state(model::AN2D) = CFAnelastics.initialize(model; consvar = θ, q)
initial_state(model::FC2D) =
    CFCompressible.initialize(model; density = CFCompressible.balanced_density(model; consvar = θ, q, pref = p0), consvar = θ, q)
run_loop(model::AN2D, state, p; kw...) = CFAnelastics.loop(state, model, CFTimeSchemes.RungeKutta4(model), p; kw...)
run_loop(model::FC2D, state, p; kw...) = CFCompressible.loop(state, model, CFTimeSchemes.RungeKutta4(model), p; kw...)
cfl_condition(model::AN2D, args...) = CFAnelastics.cfl_condition(model, args...)
cfl_condition(model::FC2D, args...) = CFCompressible.Loops.cfl_condition(model, args...)
nothing #hide

# ## Diagnostics of one's own
#
# The squared buoyancy frequency on the interior w-faces, from the differences of ϑ and q across each face,
#     N² = g ρ_b (∂v/∂ϑ δzϑ + ∂v/∂q δzq) / Δz,
# with the derivatives of the specific volume at the means of the two cells, at the pressure that sets the buoyancy
# of each model: AN2D's buoyancy is g (ρ_R v(p_R, ϑ, q) - 1), so p = p_R and ρ_b = ρ_R; FC2D's is that of the fluid at
# its own pressure, so p is the pressure of the state and ρ_b = 1/v. The walls and the halo keep N² = 0.
face_pressure_density(model::AN2D, pressure, i, J, volume) =
    ((model.reference.p_R[J - 1] + model.reference.p_R[J]) / 2, (model.reference.ρ_R[J - 1] + model.reference.ρ_R[J]) / 2)
face_pressure_density(model::FC2D, pressure, i, J, volume) = ((pressure[i, J - 1] + pressure[i, J]) / 2, nothing)

function buoyancy_frequency2!(N², model, ϑ, q, pressure)
    (; domain, dz) = model
    g = model.space.g
    volume_functions = model.fluid(:p, :consvar, :q).volume_functions
    jcells = interior_cells(domain, 2)
    for J in first(jcells) + 1:last(jcells), i in interior_cells(domain, 1)    # the interior w-faces, walls excluded
        p, ρ_R = face_pressure_density(model, pressure, i, J, nothing)
        ## (v, ∂v/∂p, ∂v/∂ϑ, ∂v/∂q) at the face
        v, _, ∂v∂ϑ, ∂v∂q = volume_functions(p, (ϑ[i, J - 1] + ϑ[i, J]) / 2, (q[i, J - 1] + q[i, J]) / 2)
        ρ_b = isnothing(ρ_R) ? inv(v) : ρ_R
        N²[i, J] = buoyancy_frequency2_from_volume(g, ρ_b, ∂v∂ϑ, ∂v∂q, (ϑ[i, J] - ϑ[i, J - 1]) / dz, (q[i, J] - q[i, J - 1]) / dz)
    end
    return N²
end

# The gradient Richardson number on the same faces, Ri = N² / S², with the shear S = ∂u/∂z averaged from the two
# vertices on either side of the face (cell i lies between the faces i and i + 1); Ri = ±Inf where S = 0.
function richardson!(Ri, model, N², ∂u_z)
    (; domain) = model
    jcells = interior_cells(domain, 2)
    for J in first(jcells) + 1:last(jcells), i in interior_cells(domain, 1)
        Ri[i, J] = richardson_gradient(N²[i, J], shear2((∂u_z[i, J] + ∂u_z[i + 1, J]) / 2))
    end
    return Ri
end

# The amplitude of the horizontal Fourier mode n of w, largest over the interior w-faces,
#     A_n = max_J (2 / Mx) |Σ_i w[i, J] exp(-2πi n x_i / Lx)|,
# with x_i the centre of cell i; for growth rates, as in the Kelvin–Helmholtz example.
function fourier_amplitude(model, w, n)
    (; domain, dx) = model
    Mx = length(interior_cells(domain, 1))
    largest = zero(dx)
    for J in interior_faces(domain, 2)
        sum_J = zero(complex(dx))
        for (k, i) in enumerate(interior_cells(domain, 1))
            sum_J += w[i, J] * cis(-2π * n * (k - 1 / 2) * dx / model.space.Lx)
        end
        largest = max(largest, 2 * abs(sum_J) / Mx)
    end
    return largest
end

# The Courant number of the next slice: `loop` sets the time step of each slice from the state at its start, with
# `cfl_condition`; the advective Courant number is then max|u| Δt/Δx + max|w| Δt/Δz.
function courant_number(model, state, scheme, (; series_interval, dt_max, cfl))
    (; domain, dx, dz) = model
    dt, _ = cfl_condition(model, scheme, state, cfl, series_interval, dt_max)
    u_max = maximum(abs, view(state.u, interior_faces(domain, 1), interior_cells(domain, 2)))
    w_max = maximum(abs, view(state.w, interior_cells(domain, 1), interior_faces(domain, 2)))
    return u_max * dt / dx + w_max * dt / dz
end

# The entries of one model: each array is allocated once, here, and zeroed (the walls and the halo stay 0).
function own_entries(model)
    w_faces = (Cell(), Face())
    N², Ri = (fill!(alloc(Float64, model.mgr, model.domain, w_faces), 0.0) for _ in 1:2)
    scheme = CFTimeSchemes.RungeKutta4(model)
    steps = (; params.series_interval, params.dt_max, params.cfl)      # captured as a local, not as the global params
    return (; N² = entry("squared buoyancy frequency", "s⁻²", w_faces,
                         (model, conservative_variable, composition, pressure) ->
                             buoyancy_frequency2!(N², model, conservative_variable, composition, pressure)),
              Ri = entry("gradient Richardson number N²/S²", "1", w_faces, (model, N², ∂u_z) -> richardson!(Ri, model, N², ∂u_z)),
              w_mode1 = entry("amplitude of the horizontal Fourier mode 1 of w", "m s⁻¹", (),
                              (model, w) -> fourier_amplitude(model, w, 1)),
              courant = entry("Courant number of the next slice", "1", (),
                              (model, state) -> courant_number(model, state, scheme, steps)))
end
entries = (an = own_entries(an), fc = own_entries(fc))
nothing #hide

# ## T2 · The diagnostics at t = 0 and after a short run
#
# A session of the book, opened on a state, computes any diagnostic by name.
function open_session(model, book, state)
    dstate, scratch = CFTimeSchemes.tendencies!(void, void, model, state, 0.0)
    return open(book; state, dstate, scratch, model)
end

# ∫ρK dV written from the state: K = (ℑx(u²) + ℑz(w²)) / 2 on the cells, the means of the squares on the two faces of
# each cell, and ρ = ρ_R for AN2D, the density of the state for FC2D.
cell_density(model::AN2D, state) = repeat(model.reference.ρ_R[interior_cells(model.domain, 2)]', params.Mx)
cell_density(model::FC2D, state) = state.m[interior_cells(model.domain, 1), interior_cells(model.domain, 2), 1]
function direct_kinetic_energy(model, state)
    (; domain, dx, dz) = model
    u = state.u[interior_faces(domain, 1), interior_cells(domain, 2)]      # Mx + 1 faces, the walls included
    w = state.w[interior_cells(domain, 1), interior_faces(domain, 2)]      # Mz + 1 faces, the walls included
    K = (u[1:end-1, :] .^ 2 .+ u[2:end, :] .^ 2 .+ w[:, 1:end-1] .^ 2 .+ w[:, 2:end] .^ 2) ./ 4
    return sum(cell_density(model, state) .* K) * dx * dz
end

# N² of one column from tools/stratification.jl: `buoyancy_frequency2_profile`, with the pressure and ρ_b of each
# model as above.
function column_N²(model, session, i)
    jcells = interior_cells(model.domain, 2)
    ϑ = CookBooks.get(session, :conservative_variable)[i, jcells]
    qc = CookBooks.get(session, :composition)[i, jcells]
    if model isa AN2D
        (; ρ_R, p_R) = model.reference
        return buoyancy_frequency2_profile(model.fluid, model.space.g, p_R[jcells], ϑ, qc, model.dz;
                                           ρ_b = (ρ_R[jcells][1:end-1] .+ ρ_R[jcells][2:end]) ./ 2)
    else
        return buoyancy_frequency2_profile(model.fluid, model.space.g, CookBooks.get(session, :pressure)[i, jcells], ϑ, qc, model.dz)
    end
end

# The bytes allocated by the second call of a recipe, with its arguments written out: `@allocated` around a splatted
# call counts the splatting itself.
second_call_bytes(recipe, a, b) = (recipe(a, b); @allocated recipe(a, b))
second_call_bytes(recipe, a, b, c) = (recipe(a, b, c); @allocated recipe(a, b, c))
second_call_bytes(recipe, a, b, c, d) = (recipe(a, b, c, d); @allocated recipe(a, b, c, d))

# The checks of one model at one state: the integral of K, N² on every column, and the bytes allocated by the second
# call of each recipe of one's own (the first allocates nothing either, as the arrays exist already, but it compiles).
function check_diagnostics(model, own, state)
    book = diagnostics(model; entries = own)
    session = open_session(model, book, state)
    K_book, K_direct = CookBooks.get(session, :integrated_kinetic_energy), direct_kinetic_energy(model, state)
    N² = CookBooks.get(session, :N²)
    jcells = interior_cells(model.domain, 2)
    N²_error = maximum(i -> maximum(abs, N²[i, first(jcells) + 1:last(jcells)] .- column_N²(model, session, i)),
                       interior_cells(model.domain, 1)) / maximum(abs, N²)
    args = (; N² = (model, CookBooks.get(session, :conservative_variable), CookBooks.get(session, :composition),
                    CookBooks.get(session, :pressure)),
              Ri = (model, N², CookBooks.get(session, :∂u_z)),
              w_mode1 = (model, CookBooks.get(session, :w)),
              courant = (model, state))
    allocated = map(name -> name => second_call_bytes(last(own[name]), args[name]...), keys(args))
    ## the time step of the next slice alone, for the Courant number: `cfl_condition` of the packages allocates an N²
    ## field at each call, once per slice in `loop`
    time_step(model, state) = cfl_condition(model, CFTimeSchemes.RungeKutta4(model), state, params.cfl,
                                            params.series_interval, params.dt_max)
    close(session)
    return (; K_book, K_direct, N²_error, allocated = Dict(allocated), cfl_bytes = second_call_bytes(time_step, model, state),
            courant = CookBooks.get(open_session(model, book, state), :courant))
end

# ## T3 · The run and its outputs
#
# Each model runs for `duration`, with an `IntegralSeries` of the energy budget at every output (every 5 ms) and
# field files every 0.1 s, NetCDF and JLD2, through `Thinned`.
series_names = (:ρK, :integrated_kinetic_energy, :integrated_potential_energy, :viscous_dissipation,
                :integrated_budget_residual, :courant, :w_mode1)
field_names = (:conservative_variable, :u, :w, :ρK, :N², :Ri)
function run_with_outputs(model, own, label)
    series = IntegralSeries(model, series_names; entries = own, file = joinpath(dir, "series_$label.nc"))
    nc = Thinned(DataFile(joinpath(dir, "fields_$label.nc"), model, field_names; entries = own), params.field_every)
    jld2 = Thinned(DataFile(joinpath(dir, "fields_$label.jld2"), model, field_names; entries = own), params.field_every)
    p = (; Nslice = round(Int, params.duration / params.series_interval), slice_size = params.series_interval,
         params.dt_max, params.cfl)
    state = run_loop(model, initial_state(model), p; outputs = Outputs(series, nc, jld2), book = diagnostics(model; entries = own))
    return series, state
end

# The restart: `restart_slices` slices, the state saved to JLD2 and read back into a new state, then as many slices
# again, against `2 restart_slices` slices without a stop. The restarted run starts its clock at 0, which changes
# nothing here: no wall depends on time.
function restart_difference(model, label)
    p(n) = (; Nslice = n, slice_size = params.restart_slice, params.dt_max, params.cfl)
    n = params.restart_slices
    uninterrupted = run_loop(model, initial_state(model), p(2n))
    halfway = run_loop(model, initial_state(model), p(n))
    file = joinpath(dir, "restart_$label.jld2")
    jldsave(file; m = halfway.m, u = halfway.u, w = halfway.w, t = n * params.restart_slice)
    reloaded = jldopen(f -> (; m = f["m"], u = f["u"], w = f["w"]), file)
    restarted = run_loop(model, reloaded, p(n))
    return maximum(name -> maximum(abs, getfield(restarted, name) .- getfield(uninterrupted, name)), (:m, :u, :w))
end

# The series and the field files at their common times: the field file holds one output in `field_every`, from the
# first; the integral of ρK over its interior cells, as `IntegralSeries` computes it, equals the series bitwise.
function thinned_difference(model, series, label)
    ρK, t = read_diagnostic(joinpath(dir, "fields_$label.nc"), :ρK)
    common = 1:params.field_every:length(series.times)
    integrals = [sum(interior(model.domain, ρK[:, :, n])) * model.dx * model.dz for n in axes(ρK, 3)]
    return (; times = t == series.times[common], values = maximum(abs, integrals .- series.values[:ρK][common]),
            nc_jld2 = read_diagnostic(joinpath(dir, "fields_$label.jld2"), :ρK)[1] == ρK)
end

# The NetCDF file in Python: xarray opens it, selects the interior by the coordinates alone (cells within [0, Lx] ×
# [0, Lz], faces too, the walls included), and prints the dimensions of u, the location attributes, the shape of the
# interior selections, and the sum of θ over the interior at the last time, in full precision.
python_reader = """
import sys, xarray as xr
ds = xr.open_dataset(sys.argv[1])
Lx, Lz = float(ds.attrs["Lx"]), float(ds.attrs["Lz"])
inside = lambda da: da.sel({d: slice(0, L) for d, L in (("x", Lx), ("X", Lx), ("z", Lz), ("Z", Lz)) if d in da.dims})
theta, u, w = (inside(ds[name]) for name in ("conservative_variable", "u", "w"))
print("u_dims=" + ",".join(ds["u"].dims))
print("locations=" + ",".join(ds[n].attrs["location"] for n in ("conservative_variable", "u", "w")))
print("shapes=" + ";".join(",".join(map(str, a.shape)) for a in (theta, u, w)))
print("theta_sum=" + repr(float(theta.isel(t=-1).sum())))
print("t_last=" + repr(float(ds["t"][-1])))
"""
function read_in_python(path)
    success(pipeline(`$(params.python) -c "import xarray, netCDF4"`; stderr = devnull)) || return nothing
    lines = split(read(`$(params.python) -c $python_reader $path`, String), '\n'; keepempty = false)
    return Dict(Pair(split(line, '='; limit = 2)...) for line in lines)
end

results = Dict{String, Any}()
for (label, model, own) in (("AN2D", an, entries.an), ("FC2D", fc, entries.fc))
    @info "$label: diagnostics at t = 0"
    initial = check_diagnostics(model, own, initial_state(model))
    @info "$label: run of $(params.duration) s"
    series, state = run_with_outputs(model, own, label)
    final = check_diagnostics(model, own, state)
    @info "$label: restart"
    restart = restart_difference(model, label)
    θ_nc, t_nc = read_diagnostic(joinpath(dir, "fields_$label.nc"), :conservative_variable)
    results[label] = (; initial, final, restart, series, thinned = thinned_difference(model, series, label),
                      python = read_in_python(joinpath(dir, "fields_$label.nc")),
                      θ_sum = sum(interior(model.domain, θ_nc[:, :, end])), t_last = t_nc[end])
end

# ## Results
println("\nmeasured against expected, $(params.Mx) × $(params.Mz) cells, $(params.duration) s")
for (label, r) in sort(collect(results); by = first)
    model = label == "AN2D" ? an : fc
    println("\n$label")
    for (when, d) in (("t = 0", r.initial), ("end", r.final))
        @printf("  %-6s ∫ρK: book %.15e, from the state %.15e (relative difference %.1e)\n", when, d.K_book, d.K_direct,
                abs(d.K_book - d.K_direct) / d.K_direct)
        @printf("         N² against tools/stratification.jl: %.1e of max|N²|; Courant number %.3f (cfl %.2f)\n",
                d.N²_error, d.courant, params.cfl)
        println("         bytes allocated by the second call of each own recipe: ", d.allocated, "; by cfl_condition: ",
                d.cfl_bytes)
    end
    println("  restart: largest difference with the uninterrupted run ", r.restart)
    println("  series and thinned files: same times ", r.thinned.times, ", largest difference of ∫ρK ", r.thinned.values,
            ", NetCDF = JLD2 ", r.thinned.nc_jld2)
    if isnothing(r.python)
        println("  Python: no xarray found with TE_PYTHON = $(params.python), check skipped")
    else
        println("  Python: ", r.python)
    end
    residual = maximum(abs, r.series.values[:integrated_budget_residual])
    println("  energy budget: max|residual| ", residual, " W m⁻¹, of max ∫ρε ",
            maximum(abs, r.series.values[:viscous_dissipation]))
end

# Tolerances: ∫ρK is the same sum in another order and another grouping, so it agrees to a few eps (10⁻¹³ relative);
# N² is the same arithmetic as tools/stratification.jl, up to the order of the face means (10⁻¹² of its largest
# value); the series and the thinned files, the restart, and NetCDF against JLD2 are bitwise; Python sums θ over the
# interior in another order (10⁻¹³ relative).
@testset "T2, T3: diagnostics and outputs" begin
    @testset "$label" for (label, r) in sort(collect(results); by = first)
        model = label == "AN2D" ? an : fc
        Mx, Mz = params.Mx, params.Mz
        @testset "diagnostics, $when" for (when, d) in (("t = 0", r.initial), ("end", r.final))
            @test d.K_book ≈ d.K_direct rtol = 1e-13
            @test d.N²_error < 1e-12
            @test d.allocated[:N²] == d.allocated[:Ri] == d.allocated[:w_mode1] == 0
            ## the Courant number allocates what `cfl_condition` allocates, and nothing more
            @test d.allocated[:courant] ≤ d.cfl_bytes
            @test 0 ≤ d.courant ≤ params.cfl
        end
        @testset "outputs" begin
            @test r.restart == 0
            @test r.thinned.times
            @test r.thinned.values == 0
            @test r.thinned.nc_jld2
        end
        @testset "NetCDF in Python" begin
            if isnothing(r.python)
                @test_skip "Python with xarray"
            else
                @test r.python["u_dims"] == "t,z,X"
                @test r.python["locations"] == "xz,Xz,xZ"
                nt = length(1:params.field_every:length(r.series.times))     # outputs in the field files
                @test r.python["shapes"] == "$nt,$Mz,$Mx;$nt,$Mz,$(Mx + 1);$nt,$(Mz + 1),$Mx"
                @test parse(Float64, r.python["theta_sum"]) ≈ r.θ_sum rtol = 1e-13
                @test parse(Float64, r.python["t_last"]) == r.t_last
            end
        end
    end
end

# ## Figures
#
# Read from the files: the series of the energy budget (NetCDF) and the field files.
series_file(label) = joinpath(dir, "series_$label.nc")
fields_file(label) = joinpath(dir, "fields_$label.nc")
labels = ("AN2D", "FC2D")

# The residual of the global energy budget, relative to the largest integral of the viscous dissipation, on a log
# axis.
fig = Figure(size = (800, 400))
ax = Axis(fig[1, 1]; yscale = log10, xlabel = "t (s)", ylabel = "|residual| / max ∫ρε dV",
          title = "residual of the budget of ∫ρ(K + P) dV")
for label in labels
    (; times, values) = read_series(series_file(label))
    lines!(ax, times, max.(abs.(values[:integrated_budget_residual]), floatmin()) ./ maximum(abs, values[:viscous_dissipation]);
           label)
end
axislegend(ax; position = :rb)
save(joinpath(dir, "budget_residual.png"), fig)
fig

# A Hovmöller diagram of the horizontal mean of θ: the bubble rises and spreads at the height where its mixed water
# matches the background.
fig = Figure(size = (900, 400))
for (column, label) in enumerate(labels)
    θ_file, t = read_diagnostic(fields_file(label), :conservative_variable)
    θ_mean = dropdims(sum(θ_file[interior_cells(domain, 1), interior_cells(domain, 2), :]; dims = 1); dims = 1) ./ params.Mx
    _, z = diagnostic_coordinates(an, :conservative_variable)
    ax_column = Axis(fig[1, column]; xlabel = "t (s)", ylabel = "z (m)", title = "$label, horizontal mean of θ")
    hm = heatmap!(ax_column, t, z, θ_mean'; colormap = :thermal)
    column == 2 && Colorbar(fig[1, 3], hm; label = "θ (K)")
end
save(joinpath(dir, "hovmoller.png"), fig)
fig

# Spectra of w: the squared amplitude of each horizontal Fourier mode, averaged over the interior w-faces, at four
# times (the discrete Fourier transform written out, as the grids are small).
fig = Figure(size = (800, 400))
ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "mode n", ylabel = "mean |ŵ_n|² (m² s⁻²)")
x, _ = diagnostic_coordinates(an, :w)
for label in labels, time in params.duration .* (0.25, 0.5, 0.75, 1.0)
    w_file, t = read_diagnostic(fields_file(label), :w)
    n_t = findmin(abs.(t .- time))[2]
    w_int = interior(domain, w_file[:, :, n_t])                # the interior cells × the w-faces, walls included
    modes = 1:params.Mx ÷ 2
    power = [sum(abs2, sum(w_int .* cis.(-2π * n .* x ./ space.Lx); dims = 1)) / size(w_int, 2) * (2 / params.Mx)^2 for n in modes]
    lines!(ax, modes, max.(power, floatmin()); label = "$label, t = $(round(t[n_t]; digits = 1)) s",
           linestyle = label == "AN2D" ? :solid : :dash)
end
axislegend(ax; position = :lb, labelsize = 9)
save(joinpath(dir, "spectra.png"), fig)
fig

# ∫ρK dV of FC2D every 5 ms and every 0.1 s. Here the two agree: the bubble starts in hydrostatic balance and makes
# little sound. Where FC2D trades energy with its sound (the thermohaline lock exchange, at about 30 Hz), only the
# finer series follows it.
fig = Figure(size = (800, 400))
ax = Axis(fig[1, 1]; xlabel = "t (s)", ylabel = "∫ρK dV (J m⁻¹)", title = "FC2D, sampling of the kinetic energy")
(; times, values) = read_series(series_file("FC2D"))
lines!(ax, times, values[:integrated_kinetic_energy]; label = "every $(params.series_interval) s")
coarse = 1:params.field_every:length(times)
scatterlines!(ax, times[coarse], values[:integrated_kinetic_energy][coarse]; label = "every $(params.field_every * params.series_interval) s")
axislegend(ax; position = :lt)
save(joinpath(dir, "sampling.png"), fig)
fig
