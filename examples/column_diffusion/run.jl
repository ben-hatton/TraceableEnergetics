# # Heat and salt diffusing to thermodynamic equilibrium
#
# This is the first example. A column of seawater-like fluid at rest, cold and salty at the bottom, warm and fresh at
# the top, diffuses its heat and salt. Where does it end? Fluxes of heat down the gradient of the potential
# temperature, and of salt down the gradient of the composition, would make both uniform. But a fluid left to itself
# ends in thermodynamic equilibrium, at uniform temperature and chemical potential, and under gravity neither the
# potential temperature nor the composition is uniform there. We run both flux laws in both models of this project, the
# fully compressible model FC2D (CFCompressible) and the anelastic model AN2D (CFAnelastics), from the same initial
# fields, and watch each run approach the end state of its law. This example demonstrates
#
#   * how to define a fluid, a tank and a grid,
#   * how to choose the walls and the schemes, and build FC2D and AN2D from them,
#   * the two laws for the fluxes of heat and salt, and the end state of each,
#   * how to set an initial condition with functions of ``(x, z)``, and build each model's state from it,
#   * how to run each model with its `loop`,
#   * how to save fields and integrals during a run, and read them back,
#   * how to compute a quantity of your own from the outputs, with the thermodynamics of the fluid,
#   * how to look at the results.
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/column_diffusion/run.jl
# ```
#
# It takes about two minutes, most of it to compile the models.
#
# ## The packages
#
# The models are built from packages of the ClimFlows ecosystem, each of which provides one piece:

using ClimFluids                   # the fluid: its equation of state and thermodynamics
using CFPlanets: Tank2D            # the physical space: a tank, with gravity
using CFBoxes                      # the grid of finite volumes, its walls and its spatial schemes
using CFDiffusionSchemes           # viscosity, and the fluxes of heat and salt
using CFTimeSchemes                # the time schemes
using LoopManagers: VectorizedCPU  # how the loops run: vectorised, on one thread
using CFCompressible               # the fully compressible model FC2D
using CFAnelastics                 # the anelastic model AN2D
using TraceableEnergetics          # initial conditions, diagnostics and outputs, for both models
using CairoMakie                   # figures

# ## The fluid
#
# A binary fluid: water with a dissolved solute, of mass fraction ``q``. Its specific volume is
#
# ```math
# v = v_0 \left[1 + α_T \left(1 + γ (p - p_0)\right) (θ - T_0) - α_q (q - q_0) - α_p (p - p_0)
#     + \tfrac{1}{2} α_{TT} (θ - T_0)^2\right],
# ```
#
# with ``θ`` the potential temperature, ``α_T`` the thermal expansion, ``α_q`` the haline contraction, ``α_p`` the
# compressibility, ``α_{TT}`` the cabbeling and ``γ`` the thermobaricity coefficient. The molar mass of the solute
# ``M_s`` and the gas constant ``R`` set its entropy of mixing, and with it its chemical potential. Sound travels at
# ``c = \sqrt{v_0 / α_p} ≈ 32`` m s⁻¹, much slower than in seawater (about 1500 m s⁻¹), so that FC2D, which resolves
# sound, can take longer time steps.
#
# The first argument names the variable that the models carry for heat, their conservative variable: the potential
# temperature, or the specific entropy (`:entropy`).

T0, q0, ρ0, p0 = 280.0, 0.035, 1000.0, 1e5

fluid = NonlinearBinaryFluid(:potential_temperature, (;
    p0, T0, q0,                    # reference pressure [Pa], temperature [K] and composition [kg/kg]
    Cp0  = 4000.0,                 # heat capacity [J kg⁻¹ K⁻¹]
    v0   = 1 / ρ0,                 # specific volume [m³ kg⁻¹]
    α_T  = 2e-4,                   # thermal expansion [K⁻¹]
    α_q  = 0.8,                    # haline contraction [(kg/kg)⁻¹]
    α_p  = 1e-6,                   # compressibility [Pa⁻¹]
    M_s  = 3.14038218e-2,          # molar mass of the solute [kg mol⁻¹]
    R    = 8.31446261815324,       # gas constant [J K⁻¹ mol⁻¹]
    α_TT = 1e-5,                   # cabbeling [K⁻²]
    γ    = 1e-7))                  # thermobaricity [Pa⁻¹]

# ## The tank and the grid
#
# The tank is 1 m wide and 0.5 m deep, under gravity ``g``; heights ``z`` are measured from its bottom.

space = Tank2D(Lx = 1.0, Lz = 0.5, g = 10.0)

# The grid has 32 cells in the vertical and only 4 across, since nothing will vary in ``x``. It is periodic in ``x``
# and bounded by walls at the bottom and the top; one halo cell on each side holds the boundary conditions.

domain = Box2D(Mx = 4, Mz = 32, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))

# ## The walls
#
# Both walls are closed: no heat or salt goes through them (the tracer conditions are given in order, heat then salt),
# and they exert no stress on the fluid. `Value(f)` would hold a tracer at a fixed value instead, and `NoSlip()` would
# hold the fluid still at the wall.

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed)
nothing #hide

# ## Two laws for the fluxes of heat and salt
#
# Molecular diffusion is slow: in water, heat would take days to diffuse across the column, and salt years. We use
# diffusivities large enough for both to reach their end state within a minute, heat first.

k_T = 1e-2          # thermal diffusivity [m² s⁻¹]
k_q = 5e-3          # salt diffusivity [m² s⁻¹]

# The down-gradient law, `ThermoFluxDowngradient`, sends heat down the gradient of the potential temperature and salt
# down the gradient of the composition:
#
# ```math
# \mathbf{J}_θ = -ρ k_T ∇θ, \qquad \mathbf{J}_q = -ρ k_q ∇q.
# ```
#
# Its fluxes vanish when θ and q are uniform, so that is where the column ends.

downgradient = ThermoFluxDowngradient(; k_T, k_q)

# The consistent law, `ThermoFluxConsistent`, follows the thermodynamics of the fluid. Heat flows down the gradient of
# the temperature ``T``, and salt down the gradient of its chemical potential ``μ`` at constant ``T``:
#
# ```math
# \mathbf{J}_\text{heat} = -ρ c_p k_T ∇T, \qquad \mathbf{J}_q = -ρ k_q (∇q - Γ ∇p), \qquad
# Γ = -\frac{∂μ / ∂p}{∂μ / ∂q},
# ```
#
# and the energy that they dissipate returns as heat, so that the total energy is conserved. ``μ`` is the chemical
# potential of the solute relative to the water, ``∂h/∂q`` at constant pressure and entropy, with ``h`` the specific
# enthalpy:
#
# ```math
# μ = -v_0 α_q (p - p_0) + R_s T \ln q, \qquad R_s = R / M_s.
# ```
#
# Its fluxes vanish at thermodynamic equilibrium, where ``T`` and ``μ`` are uniform. Under gravity, the pressure
# increases downward by ``ρ g`` per metre. So at uniform ``T`` the potential temperature, the temperature of a parcel
# brought to the pressure ``p_0`` of the bottom, increases upward at the adiabatic rate ``α_T g T / c_{p0}``: a parcel
# brought down is compressed and warms. And at uniform ``μ``, the composition decreases upward with the scale height
# ``R_s T / (α_q g) ≈ 9`` km: the salt settles.

consistent = ThermoFluxConsistent(; k_T, k_q)

# Between the centres of the bottom and top cells, a height ``H = 0.484`` m apart, the consistent law therefore ends
# with θ higher at the top by ``α_T g T_0 H / c_{p0} ≈ 6.8 × 10^{-5}`` K, and q lower by
# ``q_0 α_q g H / (R_s T_0) ≈ 1.8 × 10^{-6}``. The down-gradient law ends with uniform θ, so its ``T`` is lower at the
# top by the same amount; and with uniform q, so its ``μ`` is higher at the top by about ``α_q g H ≈ 3.9`` J kg⁻¹.

H = space.Lz * (1 - 1 / 32)
Δθ = fluid.α_T * space.g * T0 * H / fluid.Cp0            # [K]
Δq = q0 * fluid.α_q * space.g * H / (fluid.R_s * T0)     # [kg/kg]
Δμ = fluid.α_q * space.g * H                             # [J kg⁻¹]
nothing #hide

# ## The models
#
# The choices shared by all the models go in one named tuple: the grid, the space, the fluid and the walls, and the
# schemes. `Centred2` gives second-order centred fluxes, and `VortexEnergyCons` a vortex force that conserves energy.
# The viscosity is as large as the diffusivities, ``μ / ρ_0 = 10^{-2}`` m² s⁻¹. In FC2D, the water expands and contracts
# as its temperature changes, and this sets the column ringing with sound waves, which compress the water
# adiabatically and change its temperature. The viscosity damps them within a few seconds; nothing else moves.

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    viscosity_scheme = ViscosityScheme(dyn_visc = 10.0))          # dynamic viscosity [Pa s]
nothing #hide

# The fully compressible model needs nothing more than its flux law. We build it once with each law:

fc = (consistent = FC2D((; physics..., thermoflux_scheme = consistent)),
      downgradient = FC2D((; physics..., thermoflux_scheme = downgradient)))
nothing #hide

# The anelastic model also needs its reference state: a density ``ρ_R(z)``, with a pressure ``p_R(z)`` in hydrostatic
# balance with it, ``∂_z p_R = -g ρ_R``. Here it is the uniform density ρ0, with the pressure p0 at the bottom. AN2D
# evaluates its thermodynamics, ``T`` and ``μ`` included, at the reference pressure ``p_R``. The buoyancy scheme
# `ThermodynamicForcing` writes the momentum forcing in thermodynamic form, and `gauge_offset` is the constant of the
# kinematic pressure, which changes no tendency.

an_reference = AnelasticReference(domain, space, ρ0; pref = p0)
anelastic = (; buoyancy_scheme = ThermodynamicForcing(), anelastic_reference = an_reference, gauge_offset = 0.0)

an = (consistent = AN2D((; physics..., anelastic..., thermoflux_scheme = consistent)),
      downgradient = AN2D((; physics..., anelastic..., thermoflux_scheme = downgradient)))
nothing #hide

# ## The initial condition
#
# Cold and salty water at the bottom, warm and fresh water at the top: both make the bottom water denser, so the column
# is stably stratified and stays at rest.

A = 1.0             # temperature amplitude [K]
B = 1e-3            # composition amplitude [kg/kg]
k = π / space.Lz    # vertical wavenumber [m⁻¹]

θ(x, z) = T0 - A * cos(k * z)
q(x, z) = q0 + B * cos(k * z)

# The cosines have no gradient at the walls, as closed walls require. Under either law they decay as
# ``e^{-k_T k^2 t}`` and ``e^{-k_q k^2 t}``, with e-folding times of 2.5 s for heat and 5.1 s for salt, until the
# column nears the end state of its law.
#
# Each model builds its state with its own constructor, from functions of the position: its conservative variable,
# here the potential temperature θ itself, and the composition q. (A fluid that carries the entropy would take
# `consvar_from_theta(fluid, θ, q)`.) The state of AN2D holds its tracers times its reference density. FC2D carries its
# own density, so it needs one first: `balanced_density` puts each column in hydrostatic balance with its tracers, with
# the pressure `pref` at the bottom. Both start at rest. To start with a flow, the `velocity` keyword of each
# constructor takes a mean flow ``u(z)`` plus a perturbation of mass streamfunction ``ψ(X, Z)``:
# `mean_flow(an, u) .+ perturbation_velocity(an, ψ)` for AN2D, and the same with
# `perturbation_velocity(fc, ψ; density)` for FC2D.

# ## Running the models
#
# A run records its outputs at t = 0 and at the end of each of its slices. Each run gets a `DataFile` that writes
# fields to a NetCDF file, and an `IntegralSeries` that integrates fields of cells over the tank, per unit length in
# the third direction: here the salt ``ρq``, and the densities of kinetic and potential energy ``ρK`` and ``ρP``, whose
# integrals add up to the energy ``∫ρ(K + P) \, dV``. ``ρK`` and ``ρP`` come from the book of `diagnostics(model)`,
# which adds the energy budget to each model's own diagnostics. Each series is saved at the end of its run, to a NetCDF
# file too. FC2D also saves its pressure, which ``μ`` needs; that of AN2D is ``p_R``.

dir = mkpath(joinpath(@__DIR__, "output"))
names = (:potential_temperature, :temperature, :composition)
integrals = (:ρq, :ρK, :ρP)

an_files = (consistent = joinpath(dir, "column_AN2D_consistent.nc"),
            downgradient = joinpath(dir, "column_AN2D_downgradient.nc"))
fc_files = (consistent = joinpath(dir, "column_FC2D_consistent.nc"),
            downgradient = joinpath(dir, "column_FC2D_downgradient.nc"))
an_series = (consistent = IntegralSeries(an.consistent, integrals; file = joinpath(dir, "series_AN2D_consistent.nc")),
             downgradient = IntegralSeries(an.downgradient, integrals; file = joinpath(dir, "series_AN2D_downgradient.nc")))
fc_series = (consistent = IntegralSeries(fc.consistent, integrals; file = joinpath(dir, "series_FC2D_consistent.nc")),
             downgradient = IntegralSeries(fc.downgradient, integrals; file = joinpath(dir, "series_FC2D_downgradient.nc")))
nothing #hide

# `loop` runs `Nslice` slices of `slice_size` seconds each. In each slice, the time step is `cfl` times the largest
# stable step of the time scheme, here RK4, but no more than `dt_max`. For AN2D the largest stable step is set by the
# viscosity, about 12 ms; FC2D resolves sound, so it takes steps of about 0.6 ms.

params = (; Nslice = 120, slice_size = 0.5, dt_max = 0.5, cfl = 0.9)

# Each model is run by its own package. `loop` advances the state in place, so each run starts from a state of its own.

for law in (:consistent, :downgradient)
    model = an[law]
    state = CFAnelastics.initialize(model; consvar = θ, q)
    outputs = Outputs(DataFile(an_files[law], model, names), an_series[law])
    CFAnelastics.loop(state, model, CFTimeSchemes.RungeKutta4(model), params; outputs, book = diagnostics(model))
end

for law in (:consistent, :downgradient)
    model = fc[law]
    density = CFCompressible.balanced_density(model; consvar = θ, q, pref = p0)
    state = CFCompressible.initialize(model; density, consvar = θ, q)
    outputs = Outputs(DataFile(fc_files[law], model, (names..., :pressure)), fc_series[law])
    CFCompressible.loop(state, model, CFTimeSchemes.RungeKutta4(model), params; outputs, book = diagnostics(model))
end
nothing #hide

# ## The results
#
# `read_diagnostic` reads a field back from a file, as an (x, z, t) array that includes the halo cells, with the times
# of the outputs. `diagnostic_coordinates` gives the coordinates of the interior points. Nothing varies in ``x``, so we
# take the profiles of the first column of cells, as (z, t) arrays: index 1 along x and z is a halo cell, so the
# interior starts at index 2.

column(file, name) = read_diagnostic(file, name)[1][2, 2:end-1, :]

_, t = read_diagnostic(an_files.consistent, :temperature)
x, z = diagnostic_coordinates(an.consistent, :temperature)
nothing #hide

# The profiles at t = 0, 2, 4 and 8 s, with the consistent law: AN2D as lines, FC2D as dots. Heat diffuses faster than
# salt, and the two models are indistinguishable. So are the two laws at this scale.

fig = Figure(size = (900, 500))
ax_θ = Axis(fig[1, 1]; xlabel = "potential temperature θ (K)", ylabel = "height z (m)")
ax_q = Axis(fig[1, 2]; xlabel = "composition q (kg/kg)")

θ_an, θ_fc = column(an_files.consistent, :potential_temperature), column(fc_files.consistent, :potential_temperature)
q_an, q_fc = column(an_files.consistent, :composition), column(fc_files.consistent, :composition)
for (i, time) in enumerate((0, 2, 4, 8))
    n = findfirst(≈(time), t)                # the output at that time
    color = Makie.wong_colors()[i]
    lines!(ax_θ, θ_an[:, n], z; color, label = "t = $(round(Int, t[n])) s")
    scatter!(ax_θ, θ_fc[:, n], z; color, markersize = 6)
    lines!(ax_q, q_an[:, n], z; color)
    scatter!(ax_q, q_fc[:, n], z; color, markersize = 6)
end
axislegend(ax_θ; position = :rb)

save(joinpath(dir, "column_diffusion.png"), fig)
fig

# The same profiles as a video, one frame per output, every 0.5 s. With Makie, the frame number is an `Observable`;
# the profiles and the title are `lift`ed from it, so that they follow it, and `record` steps it through the outputs.

frame = Observable(1)
fig = Figure(size = (900, 500))
Label(fig[0, 1:2], lift(n -> "consistent law, t = $(t[n]) s: AN2D (lines), FC2D (dots)", frame))
ax_θ = Axis(fig[1, 1]; xlabel = "potential temperature θ (K)", ylabel = "height z (m)")
ax_q = Axis(fig[1, 2]; xlabel = "composition q (kg/kg)")
lines!(ax_θ, lift(n -> θ_an[:, n], frame), z)
scatter!(ax_θ, lift(n -> θ_fc[:, n], frame), z; color = Makie.wong_colors()[2], markersize = 6)
lines!(ax_q, lift(n -> q_an[:, n], frame), z)
scatter!(ax_q, lift(n -> q_fc[:, n], frame), z; color = Makie.wong_colors()[2], markersize = 6)
## fixed axes, those of the initial profiles
xlims!(ax_θ, T0 - 1.1A, T0 + 1.1A)
xlims!(ax_q, q0 - 1.1B, q0 + 1.1B)
record(fig, joinpath(dir, "column_diffusion.mp4"), eachindex(t); framerate = 10) do n
    frame[] = n
end
nothing #hide

# ![](output/column_diffusion.mp4)

# To see where each run ends, we measure how far θ, T, q and μ are from uniform: their spread over the column, the
# largest value minus the smallest, at each output. The models output θ, T and q; we compute μ from them with the
# thermodynamics of the fluid, which ClimFluids gives as functions of chosen variables, here ``(p, T, q)``:

## the spread max - min of each profile (column) of a (z, t) array
spread(f) = vec(maximum(f; dims = 1) .- minimum(f; dims = 1))

## the chemical potential μ(p, T, q) of the fluid [J kg⁻¹]
μ(p, T, q) = fluid(:p, :T, :q).chemical_potential(p, T, q)

## the spreads of θ, T, q and μ in one run, from its file and its pressure p
function spreads(file, p)
    T, q = column(file, :temperature), column(file, :composition)
    return (; θ = spread(column(file, :potential_temperature)), T = spread(T), q = spread(q), μ = spread(μ.(p, T, q)))
end

an_spreads = map(file -> spreads(file, an_reference.p_R[2:end-1]), an_files)
fc_spreads = map(file -> spreads(file, column(file, :pressure)), fc_files)
nothing #hide

# Each run ends at the end state of its law. With the consistent law, the spreads of ``T`` and ``μ`` keep falling, at
# the rates of the slowest modes, to 10⁻¹⁰ K and 0.03 J kg⁻¹ by t = 60 s, while those of θ and q level off at
# the values predicted above. With the down-gradient law it is the other way round. Along the way, the spreads of its
# ``T`` and ``μ`` pass through a minimum, as their profiles turn over from the initial slope to the final one, of the
# opposite sign.

for (model, model_spreads) in ("AN2D" => an_spreads, "FC2D" => fc_spreads), law in (:consistent, :downgradient)
    s = map(f -> round(f[end]; sigdigits = 3), model_spreads[law])     # the spreads at the end
    println("$model, $law law, spreads at t = $(t[end]) s: θ $(s.θ) K, T $(s.T) K, q $(s.q), μ $(s.μ) J/kg")
end
println("predicted end states: θ (consistent) and T (down-gradient) $(round(Δθ; sigdigits = 3)) K, ",
        "q (consistent) $(round(Δq; sigdigits = 3)), μ (down-gradient) $(round(Δμ; sigdigits = 3)) J/kg")

# Salt goes through neither wall, so both laws conserve the salt content to round-off. Diffusion mixes the stable
# column and lifts its centre of mass: its gravitational potential energy rises by
# ``2 ρ_0 g L_x (α_T A + α_q B) / k^2 ≈ 0.51`` J m⁻¹. The consistent law draws this energy from the internal energy of
# the fluid, so the total energy changes only by round-off, at most 5 × 10⁻⁶ J m⁻¹ out of an enthalpy of
# ``ρ_0 L_x L_z c_{p0} T_0 ≈ 5.6 × 10^8`` J m⁻¹. The down-gradient law has no such source, and its total energy rises by
# 0.51 J m⁻¹.
#
# `read_series` reads a series back from its file, as the times and a dictionary of values, one vector per name.

for (model, model_series) in ("AN2D" => an_series, "FC2D" => fc_series), law in (:consistent, :downgradient)
    integral = read_series(model_series[law].file).values
    salt = integral[:ρq]
    energy = integral[:ρK] .+ integral[:ρP]
    println("$model, $law law: relative change of the salt content ",
            round((salt[end] - salt[1]) / salt[1]; sigdigits = 2),
            ", change of the energy ", round(energy[end] - energy[1]; sigdigits = 2), " J m⁻¹")
end

# The spreads on a logarithmic scale, the consistent law in blue and the down-gradient law in orange, AN2D as lines
# and FC2D as dots; the dashed lines are the predicted end states.

fig = Figure(size = (900, 700))
panels = ((:θ, "spread of θ (K)", Δθ, 1, 1), (:q, "spread of q (kg/kg)", Δq, 1, 2),
          (:T, "spread of T (K)", Δθ, 2, 1), (:μ, "spread of μ (J kg⁻¹)", Δμ, 2, 2))
for (name, ylabel, prediction, row, col) in panels
    ax = Axis(fig[row, col]; yscale = log10, xlabel = "time t (s)", ylabel)
    for (law, label, color) in ((:consistent, "consistent", Makie.wong_colors()[1]),
                                (:downgradient, "down-gradient", Makie.wong_colors()[2]))
        lines!(ax, t, an_spreads[law][name]; color, label)
        scatter!(ax, t, fc_spreads[law][name]; color, markersize = 6)
    end
    hlines!(ax, prediction; color = :black, linestyle = :dash, linewidth = 1, label = "predicted end state")
    row == col == 1 && axislegend(ax; position = :rt)
end

save(joinpath(dir, "column_equilibrium.png"), fig)
fig
