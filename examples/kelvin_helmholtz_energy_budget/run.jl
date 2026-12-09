# # The energy budget of a shear layer
#
# This is the seventh example. The shear layer of the third example rolls up into billows, and lifts cold water over
# warm as it does: kinetic energy becomes potential energy. Viscosity then turns kinetic energy into heat, which is
# potential energy too. Both models of this project, the fully compressible model FC2D and the anelastic model AN2D,
# conserve energy exactly in space, so each of these exchanges is a term of a budget that closes. We follow the budget
# of the whole box in time, and map its terms where the billows form. This example demonstrates
#
#   * the diagnostics of the energy budget, and how to list them with `diagnostic_info`,
#   * how to follow integrals over the box in time with an `IntegralSeries`,
#   * how to save maps less often than integrals, with `Thinned`,
#   * the budget of the whole box closing, to round-off,
#   * maps of the local terms of the budget, read back from a data file.
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/kelvin_helmholtz_energy_budget/run.jl
# ```
#
# It takes about six minutes, two of them to compile the models and most of the rest for FC2D, which resolves sound.
#
# ## The packages

using ClimFluids                   # the fluid: its equation of state and thermodynamics
using CFPlanets: Tank2D            # the physical space: a tank, with gravity
using CFBoxes                      # the grid of finite volumes, its walls and its spatial schemes
using CFDiffusionSchemes           # viscosity, and the fluxes of heat and salt
using CFTimeSchemes                # the time schemes
using LoopManagers: VectorizedCPU  # how the loops run: vectorised, on one thread
using CFCompressible               # the fully compressible model FC2D
using CFAnelastics                 # the anelastic model AN2D
using TraceableEnergetics          # initial conditions, diagnostics and outputs, for both models
using LinearAlgebra                # the eigenvalue problem of the linear stability
using CairoMakie                   # figures

# ## The fluid
#
# The binary fluid of the previous examples.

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

# ## The shear layer
#
# The layer of the third example, with the same thickness, jump of velocity, grid and viscosity,
#
# ```math
# u(z) = \frac{Δu}{2} \tanh\left(\frac{z - L_z/2}{δ}\right), \qquad
# θ(z) = T_0 + \frac{Δθ}{2} \tanh\left(\frac{z - L_z/2}{δ}\right),
# ```
#
# but twenty times more strongly stratified, so that lifting cold water costs the billows a visible part of their
# energy: the Richardson number at the centre of the layer is ``Ri_0 = 2 g α_T Δθ δ / Δu^2 = 0.05``, still below 1/4,
# with ``Δθ = 10`` K. Over these 10 K the cabbeling of the fluid changes its thermal expansion by ±25 %, which the
# buoyancy frequency below takes into account.

Lz, g = 0.5, 10.0                 # depth of the tank [m] and gravity [m s⁻²]
δ = 0.05                          # thickness of the shear layer [m]
Δu = 0.2                          # jump of velocity [m s⁻¹]
Ri0 = 0.05                        # Richardson number at the centre of the layer
Δθ = Ri0 * Δu^2 / (2 * g * fluid.α_T * δ)    # jump of potential temperature [K]
Mz = 64                           # cells across the depth
dz = Lz / Mz                      # size of the cells [m]
ν = κ = 2e-5                      # kinematic viscosity and diffusivity of heat and salt [m² s⁻¹]

u(z) = Δu / 2 * tanh((z - Lz / 2) / δ)
θ(x, z) = T0 + Δθ / 2 * tanh((z - Lz / 2) / δ)
q(x, z) = q0
nothing #hide

# ## The fastest-growing wave
#
# As in the third example, the Taylor–Goldstein problem on the profiles of the layer, with the buoyancy frequency of
# each model, gives the fastest wave (the solver is in the folder of the third example, and the buoyancy frequency in
# tools/stratification.jl):

include(joinpath(@__DIR__, "..", "kelvin_helmholtz", "taylor_goldstein.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "stratification.jl"))

z_cells = ((1:Mz) .- 1 / 2) .* dz
ū, θ̄, q̄ = u.(z_cells), θ.(0, z_cells), q.(0, z_cells)
p_R = p0 .- ρ0 * g .* z_cells                                  # AN2D's reference pressure, about ρ0
p_FC = hydrostatic_pressure(fluid, g, θ̄, q̄, dz; pref = p0)     # FC2D's pressure at rest
profiles = (an = (; ū, N² = buoyancy_frequency2_profile(fluid, g, p_R, θ̄, q̄, dz; ρ_b = ρ0)),
            fc = (; ū, N² = buoyancy_frequency2_profile(fluid, g, p_FC, θ̄, q̄, dz)))

ks = range(0.1, 1.0, 46) ./ δ
k = ks[argmax([taylor_goldstein(k, profiles.an, ν, κ, dz).σ for k in ks])]
stability = map(p -> taylor_goldstein(k, p, ν, κ, dz), profiles)
println("fastest wave: k δ = $(round(k * δ; digits = 2)), σ = $(round(stability.an.σ; sigdigits = 4)) s⁻¹ (AN2D), ",
        "$(round(stability.fc.σ; sigdigits = 4)) s⁻¹ (FC2D)")

# ## The tank and the models
#
# The tank holds two wavelengths of the fastest wave, periodic in ``x``, between walls at the bottom and the top that
# let no heat or salt through and exert no stress, with square cells. AN2D is built about the uniform density ρ0.

Lx = 2 * 2π / k
Mx = round(Int, Lx / dz)
space = Tank2D(; Lx, Lz, g)
domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed)

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = κ, k_q = κ),   # diffusivities of heat and salt [m² s⁻¹]
    viscosity_scheme = ViscosityScheme(dyn_visc = ρ0 * ν))        # dynamic viscosity [Pa s]

fc = FC2D(physics)
an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
          anelastic_reference = AnelasticReference(domain, space, ρ0; pref = p0), gauge_offset = 0.0))
nothing #hide

# ## The initial states
#
# Each model starts from the layer and its own fastest wave, with a vertical velocity of at most ``w_0 = 10^{-3}``
# m s⁻¹, through the mass streamfunction ``ψ = \mathrm{Re}(i ρ_0 \hat w(Z) e^{i k X} / k)``, as in the third example.

w0 = 1e-3                                            # largest vertical velocity of the wave [m s⁻¹]
function streamfunction(ŵ)
    ŵ_faces = w0 .* ŵ ./ ŵ[argmax(abs.(ŵ))]          # on the w-faces, from the bottom
    ŵ_at(Z) = ŵ_faces[clamp(round(Int, Z / dz) + 1, 1, Mz + 1)]
    return (X, Z) -> real(im * ρ0 * ŵ_at(Z) * exp(im * k * X) / k)
end

density = CFCompressible.balanced_density(fc; consvar = θ, q, pref = p0)
an_state = CFAnelastics.initialize(an; consvar = θ, q,
                                   velocity = mean_flow(an, u) .+ perturbation_velocity(an, streamfunction(stability.an.ŵ)))
fc_state = CFCompressible.initialize(fc; density, consvar = θ, q,
                                     velocity = mean_flow(fc, u) .+ perturbation_velocity(fc, streamfunction(stability.fc.ŵ); density))
nothing #hide

# ## The energy budget
#
# With ``K = |\mathbf{u}|^2 / 2`` the kinetic energy and ``P`` the potential energy per unit mass (the enthalpy, minus
# the pressure work, plus the geopotential), the energy densities change as
#
# ```math
# \begin{aligned}
# ∂_t(ρK) &= -∇·\mathbf{J}_K + C - ρε_K + \mathrm{VF}, \\
# ∂_t(ρP) &= -∇·\mathbf{J}_P - C - Q_ϑ - Q_q + Q,
# \end{aligned}
# ```
#
# with ``\mathbf{J}_K`` and ``\mathbf{J}_P`` their fluxes, ``C`` the conversion from potential to kinetic energy,
# ``ρε_K`` the viscous dissipation, ``Q`` the heating, ``Q_ϑ`` and ``Q_q`` the work of the fluxes of heat and salt
# against the gradients of their potentials, and VF the work of the vortex force. The heating is
# ``Q = Q_ϑ + Q_q + ρε_K``: what viscosity takes from ``K`` returns to ``P``. The fluxes are zero through the walls, and
# VF is zero in the integral over the box, so the energy of the box ``∫ρ(K + P)\,dV`` stays constant.
#
# Each term is a diagnostic of both models. `diagnostic_info` lists the diagnostics of a model, with their long
# names, units and grid locations:

info = diagnostic_info(an)
for name in (:ρK, :ρP, :conversion, :viscous_dissipation, :heating, :vortex_work, :integrated_budget_residual)
    println(rpad(name, 28), info[name].long_name, " [", info[name].units, "]")
end

# The conversion in FC2D needs a reference profile of density and pressure, which FC2D does not have: we give it
# AN2D's, in the book of its diagnostics.

an_book = diagnostics(an)
fc_book = diagnostics(fc; reference = an.reference)
nothing #hide

# ## The outputs
#
# An `IntegralSeries` keeps the integral over the box of each diagnostic on the cells, and the value of each number,
# at every output: cheap, so we output every 50 ms. The maps of the terms take more room: a `DataFile` keeps them
# every 0.5 s, through `Thinned`, which passes on one output in `every`, and a video of the potential temperature and
# one of the conversion keep a frame every 0.25 s.

budget_terms = (:ρK, :ρP, :conversion, :viscous_dissipation, :heating, :heating_consvar, :heating_composition,
                :integrated_energy_tendency, :integrated_vortex_work, :integrated_budget_residual)
map_terms = (:conservative_variable, :dρK, :conversion, :viscous_dissipation, :div_kinetic_flux_rev,
             :div_kinetic_flux_irr, :vortex_work)

dir = mkpath(joinpath(@__DIR__, "output"))
function budget_outputs(model, label)
    series = IntegralSeries(model, budget_terms; file = joinpath(dir, "budget_$label.nc"))
    maps = Thinned(DataFile(joinpath(dir, "maps_$label.nc"), model, map_terms), 10)
    videos = (θ = Thinned(DiagnosticVideo(model, :conservative_variable), 5),
              C = Thinned(DiagnosticVideo(model, :conversion), 5))
    return series, maps, videos
end
an_series, an_maps, an_videos = budget_outputs(an, "AN2D")
fc_series, fc_maps, fc_videos = budget_outputs(fc, "FC2D")
nothing #hide

# ## Running the models
#
# Each model runs for 30 s.

params = (; Nslice = 600, slice_size = 0.05, dt_max = 0.05, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), params;
                  outputs = Outputs(an_series, an_maps, an_videos...), book = an_book)
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), params;
                    outputs = Outputs(fc_series, fc_maps, fc_videos...), book = fc_book)
nothing #hide

# The potential temperature, the two models side by side: the billows roll up, and the overturned water mixes. The
# grid resolves the filaments, and the temperature stays within its initial range.

save(joinpath(dir, "kelvin_helmholtz_energy_budget.mp4"), an_videos.θ.output, fc_videos.θ.output)
nothing #hide

# ![](output/kelvin_helmholtz_energy_budget.mp4)
#
# and the conversion ``C``, positive where potential energy becomes kinetic energy, with a colour scale centred on
# zero:

C_max = maximum(maximum(abs, f) for f in an_videos.C.output.frames)
save(joinpath(dir, "kelvin_helmholtz_conversion.mp4"), an_videos.C.output, fc_videos.C.output;
     colormap = :balance, colorrange = (-C_max, C_max))
nothing #hide

# ![](output/kelvin_helmholtz_conversion.mp4)
#
# ## The budget of the box
#
# `read_series` reads the series back from their files: the times, and a dictionary of the series by name.

an_budget, fc_budget = read_series(an_series.file), read_series(fc_series.file)
nothing #hide

# As the billows roll up, the kinetic energy falls and the potential energy rises by as much: the billows lift cold
# water, and viscosity turns kinetic energy into heat, which is potential energy too. The sum stays constant.

function energy_changes(budget)
    ΔK = budget.values[:ρK] .- budget.values[:ρK][1]
    ΔP = budget.values[:ρP] .- budget.values[:ρP][1]
    return ΔK, ΔP
end

fig = Figure(size = (900, 700))
for (row, (label, budget)) in enumerate((("AN2D", an_budget), ("FC2D", fc_budget)))
    ΔK, ΔP = energy_changes(budget)
    t = budget.times
    ax = Axis(fig[row, 1]; title = label, ylabel = "change from t = 0 (J m⁻¹)", xlabel = row == 2 ? "time t (s)" : "")
    lines!(ax, t, ΔK; label = "∫ρK")
    lines!(ax, t, ΔP; label = "∫ρP")
    lines!(ax, t, ΔK .+ ΔP; color = :black, linestyle = :dash, label = "∫ρ(K + P)")
    row == 1 && axislegend(ax; position = :lb)
end

save(joinpath(dir, "kelvin_helmholtz_energy.png"), fig)
fig

# The rates at which the kinetic energy changes: the conversion ``∫C`` and the dissipation ``∫ρε_K``. The conversion is
# negative while the billows roll up: kinetic energy becomes potential energy, fastest about 16 s in, at more than twice
# the rate of the dissipation. Then it turns positive, as the cold water lifted into the billows falls back and returns
# part of the potential energy. The two models agree; FC2D's conversion also holds the work of its sound, a faint
# jitter here. The eighth example shows sound that carries more energy.

fig = Figure(size = (900, 700))
for (row, (label, budget)) in enumerate((("AN2D", an_budget), ("FC2D", fc_budget)))
    ax = Axis(fig[row, 1]; title = label, ylabel = "W m⁻¹", xlabel = row == 2 ? "time t (s)" : "")
    t = budget.times
    lines!(ax, t, budget.values[:conversion]; label = "∫C")
    lines!(ax, t, -budget.values[:viscous_dissipation]; label = "-∫ρε_K")
    row == 1 && axislegend(ax; position = :lb)
end

save(joinpath(dir, "kelvin_helmholtz_conversion.png"), fig)
fig

# The budget of the box closes: the residual
# ``\frac{d}{dt}∫ρ(K + P)\,dV + ∮(\mathbf{J}_K + \mathbf{J}_P)·d\mathbf{S} - ∫\mathrm{VF}\,dV``, evaluated from the
# tendencies of the model at each output, is round-off: about 10⁻¹⁴ of ``∫ρP`` per second. The heating closes too:
# ``∫Q = ∫(Q_ϑ + Q_q + ρε_K)``.

for (label, budget) in (("AN2D", an_budget), ("FC2D", fc_budget))
    v = budget.values
    scale = maximum(abs, v[:conversion])
    heating_residual = v[:heating] .- v[:heating_consvar] .- v[:heating_composition] .- v[:viscous_dissipation]
    println("$label: largest |∫C| = $(round(scale; sigdigits = 3)) W m⁻¹; largest residual of the budget ",
            round(maximum(abs, v[:integrated_budget_residual]); sigdigits = 2), " W m⁻¹, of the heating ",
            round(maximum(abs, heating_residual); sigdigits = 2), " W m⁻¹; largest |∫VF| ",
            round(maximum(abs, v[:integrated_vortex_work]); sigdigits = 2), " W m⁻¹")
end

# ## Maps of the budget of kinetic energy
#
# Where does the kinetic energy go? The data files hold maps of the terms of its budget every 0.5 s. We read them back
# with `read_diagnostic`, which returns each field with its halo, and `interior` strips the halo. At the time of the
# largest conversion in AN2D, the terms of
#
# ```math
# ∂_t(ρK) = -∇·\mathbf{J}_K^\text{rev} - ∇·\mathbf{J}_K^\text{irr} + C - ρε_K + \mathrm{VF},
# ```
#
# with ``\mathbf{J}_K^\text{rev} = ρK\mathbf{u}`` the flux of ``K`` carried by the flow and
# ``\mathbf{J}_K^\text{irr} = -\mathbf{u}·τ`` the work of the viscous stress ``τ``:

an_maps_file = joinpath(dir, "maps_AN2D.nc")
_, t_maps = read_diagnostic(an_maps_file, :dρK)
C_series = an_budget.values[:conversion]
n = argmin(abs.(t_maps .- an_budget.times[argmax(abs.(C_series))]))
read_map(name) = interior(domain, read_diagnostic(an_maps_file, name)[1][:, :, n])
panels = ((:dρK, 1, "∂ₜ(ρK)"), (:div_kinetic_flux_rev, -1, "-∇·J_K^rev"), (:div_kinetic_flux_irr, -1, "-∇·J_K^irr"),
          (:conversion, 1, "C"), (:viscous_dissipation, -1, "-ρε_K"), (:vortex_work, 1, "VF"))

x, z = diagnostic_coordinates(an, :dρK)
fig = Figure(size = (1200, 600))
for (i, (name, sign, title)) in enumerate(panels)
    field = sign .* read_map(name)
    limit = maximum(abs, field)
    ax = Axis(fig[(i - 1) ÷ 3 + 1, (i - 1) % 3 + 1]; title, aspect = DataAspect())
    heatmap!(ax, x, z, field; colormap = :balance, colorrange = (-limit, limit))
    hidedecorations!(ax)
end
Label(fig[0, :], "AN2D, t = $(round(t_maps[n]; digits = 1)) s: the terms of the budget of ρK (W m⁻³), each on its own colour scale")
Colorbar(fig[1:2, 4]; colormap = :balance, limits = (-1, 1), ticks = ([-1, 0, 1], ["-max", "0", "max"]))

save(joinpath(dir, "kelvin_helmholtz_budget_maps.png"), fig)
fig

# The flux carried by the flow and the conversion are large patterns around each billow, of both signs, which leave
# only the small ``∫C`` in the integral. The viscous terms act in the thin braids between the billows, where the work
# of the vortex force also has the structure of the grid: it moves kinetic energy between neighbouring cells, and is
# zero in the integral.
