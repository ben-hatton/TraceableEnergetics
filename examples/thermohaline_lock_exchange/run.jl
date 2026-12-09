# # A thermohaline lock exchange and its available energy
#
# This is the eighth example. A closed tank holds warm, salty water on the left and cold, fresh water on the right. The
# salt offsets part of the difference of density due to heat, but the warm water is still lighter: it slides over the
# cold water, which runs under it, as a gravity current. Not all of the potential energy of the water can become
# motion: only what it would release by settling into the state of least potential energy, its *available* energy.
# Both models of this project, the fully compressible model FC2D and the anelastic model AN2D, find that state, the
# Lorenz reference state, at every output, and follow the budget of the available energy. This example demonstrates
#
#   * how to compute the Lorenz reference state of each model during a run (`AnelasticLorenzReference`,
#     `CompressibleLorenzReference`, `ExactRearrangement`),
#   * the available energy of each parcel, AE = ACE + APE, and its maps,
#   * the budget of the available energy: its conversion into kinetic energy, and its generation by heat and salt,
#   * the available compressible energy (ACE) of FC2D, which sound carries away, and AN2D does not have.
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/thermohaline_lock_exchange/run.jl
# ```
#
# It takes about five minutes, most of it to find the reference state of each model at every output.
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
using TraceableEnergetics          # initial conditions, diagnostics, reference states and outputs, for both models
using CairoMakie                   # figures

# ## The fluid
#
# The binary fluid of the first example, whose specific volume is
#
# ```math
# v = v_0 \left[1 + α_T \left(1 + γ (p - p_0)\right) (θ - T_0) - α_q (q - q_0) - α_p (p - p_0)
#     + \tfrac{1}{2} α_{TT} (θ - T_0)^2\right].
# ```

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

# ## The tank, the grid and the walls
#
# The tank of the previous examples, 1 m wide and 0.5 m deep, now closed on all four sides by walls that let no heat or
# salt through and exert no stress, with 64 × 32 cells.

space = Tank2D(Lx = 1.0, Lz = 0.5, g = 10.0)
domain = Box2D(Mx = 64, Mz = 32, Hx = 1, Hz = 1, boundary = (Bounded, Bounded))

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; left = closed, right = closed, bottom = closed, top = closed)
nothing #hide

# ## The fully compressible model
#
# Heat diffuses three times faster than salt, as in water, so the two change the available energy at different rates.

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = 1e-4, k_q = 3e-5),   # diffusivities of heat and salt [m² s⁻¹]
    viscosity_scheme = ViscosityScheme(dyn_visc = 1e-3))                # dynamic viscosity [Pa s]

fc = FC2D(physics)
nothing #hide

# ## The background and the lock
#
# The background is stably stratified, with a buoyancy frequency ``N^2 = 10^{-3}`` s⁻², so that every parcel has a
# well-defined height in the reference state. Its composition is uniform.

N² = 1e-3                                       # buoyancy frequency of the background [s⁻²]
Γ = N² / (space.g * fluid.α_T)                  # gradient of its potential temperature [K m⁻¹]
θ_background(x, z) = T0 + Γ * (z - space.Lz / 2)
q_background(x, z) = q0
nothing #hide

# The lock: warmer by ``Δθ`` and saltier by ``Δq`` on the left, colder and fresher on the right, with a front of width
# ``δ`` in the middle. The salt offsets ``α_q Δq / (α_T Δθ) = 40\,\%`` of the difference of density due to heat.

Δθ, Δq, δ = 3.0, 3e-4, 0.05
side(x) = -tanh((x - space.Lx / 2) / δ)         # 1 on the left, -1 on the right
θ_lock(x, z) = θ_background(x, z) + Δθ * side(x)
q_lock(x, z) = q_background(x, z) + Δq * side(x)
nothing #hide

# ## The anelastic model, about the background
#
# As in the second example, AN2D's reference profile is a column of FC2D's background at rest, in hydrostatic balance
# with the pressure p0 at the bottom.

ρ_background = CFCompressible.balanced_density(fc; consvar = θ_background, q = q_background, pref = p0)
ρ_R = interior(domain, ρ_background)[1, :]
an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
          anelastic_reference = AnelasticReference(domain, space, ρ_R; pref = p0), gauge_offset = 0.0))
nothing #hide

# ## The initial states
#
# Both models start at rest, with the density of the background: the two waters are put in place as if heated and
# salted at constant volume. AN2D's density is its reference density anyway. In FC2D, the pressure of each water then
# differs from that of the background, by ``Δp = -(∂_θ v \, Δθ + ∂_q v \, Δq) / ∂_p v``, about ±360 Pa: the water is
# compressed or expanded, and will release this as sound.

an_state = CFAnelastics.initialize(an; consvar = θ_lock, q = q_lock)
fc_state = CFCompressible.initialize(fc; density = ρ_background, consvar = θ_lock, q = q_lock)
nothing #hide

# ## The available energy
#
# The Lorenz reference state rearranges the parcels of the fluid, each keeping its mass, ``θ`` and ``q``, into the
# state at rest of least potential energy that fills the tank: a pressure ``P_*(z)``, and a height ``z_*`` for each
# parcel. A parcel at height ``z`` and pressure ``p`` has the available energy
#
# ```math
# Π = Σ(θ, q, z, p) - Σ(θ, q, z_*, P_*(z_*)) - (p - P_*(z)) \, ∂_p Σ(θ, q, z, p),
# ```
#
# with ``Σ = h + g z`` the potential of the model (``h`` the specific enthalpy), the sum of two parts,
#
# ```math
# \begin{aligned}
# Π_1 &= Σ(θ, q, z, p) - Σ(θ, q, z, P_*(z)) - (p - P_*(z)) \, ∂_p Σ(θ, q, z, p), \\
# Π_2 &= Σ(θ, q, z, P_*(z)) - Σ(θ, q, z_*, P_*(z_*)).
# \end{aligned}
# ```
#
# The available compressible energy (ACE) ``Π_1`` is that of the compression from ``P_*(z)`` to ``p`` at the height of
# the parcel, about ``|∂_p v| (p - P_*)^2 / 2``; it is zero in AN2D, whose ``Σ`` is linear in ``p``. The available
# potential energy (APE) ``Π_2`` is that of the displacement of the parcel from ``z_*`` to ``z`` through the reference
# state.
#
# The reference state of each model is found by an exact rearrangement of its parcels (a transportation problem,
# solved by `ExactRearrangement`). It is given to the book of diagnostics, which computes it once per output. As in
# the seventh example, FC2D takes AN2D's reference profile for the conversion between ``P`` and ``K``.

an_lorenz = AnelasticLorenzReference(an, ExactRearrangement())
fc_lorenz = CompressibleLorenzReference(fc, ExactRearrangement())
an_book = diagnostics(an; reference_state = an_lorenz)
fc_book = diagnostics(fc; reference = an.reference, reference_state = fc_lorenz)
nothing #hide

# ## The budget of the available energy
#
# With ``K`` the kinetic energy, the available energy is converted into kinetic energy by ``C_\text{ACE}`` and
# ``C_\text{APE}``, and generated or destroyed by the fluxes of heat and salt. In the integral over the closed tank,
#
# ```math
# \begin{aligned}
# \frac{d}{dt}∫ρΠ_1\,dV &= -∫C_\text{ACE}\,dV + G_\text{ACE} + ∫R_{Π_1}\,dV, \\
# \frac{d}{dt}∫ρΠ_2\,dV &= -∫C_\text{APE}\,dV + G_\text{APE} + ∫R_{Π_2}\,dV.
# \end{aligned}
# ```
#
# The generation ``G = G_\text{ACE} + G_\text{APE}`` compares the heatings of the parcel, ``Q_ϑ``, ``Q_q`` and ``Q``,
# with those it would have at its reference state, ``Q^*_ϑ``, ``Q^*_q`` and ``Q^*``, and ``G_\text{ACE}`` with those at
# the intermediate state ``(z, P_*(z))``, ``\tilde Q_ϑ``, ``\tilde Q_q`` and ``\tilde Q``:
#
# ```math
# \begin{aligned}
# G_\text{ACE} &= ∫\left(-(Q_ϑ - \tilde Q_ϑ) - (Q_q - \tilde Q_q) + Q - \tilde Q\right) dV, \\
# G_\text{APE} &= ∫\left(-(\tilde Q_ϑ - Q^*_ϑ) - (\tilde Q_q - Q^*_q) + \tilde Q - Q^*\right) dV.
# \end{aligned}
# ```
#
# The terms ``R_{Π_1}`` and ``R_{Π_2}`` come from the change of ``P_*`` in time; their sum integrates to zero.
#
# ## The outputs
#
# The sound in FC2D exchanges ACE with kinetic energy at 16 to 32 Hz. An `IntegralSeries` keeps the integrals of the
# terms of the budget every 2.5 ms, finer than the sound; a `DataFile` keeps maps of the available energy every 0.1 s,
# and a video of the potential temperature a frame every 0.1 s.

budget_terms = (:integrated_kinetic_energy, :integrated_potential_energy, :integrated_AE, :integrated_ACE,
                :integrated_APE, :background_potential_energy, :integrated_budget_residual,
                :conversion, :conversion_ACE, :conversion_APE, :viscous_dissipation,
                :heating_consvar, :heating_composition, :heating,
                :heating_consvar_at_p_star, :heating_composition_at_p_star, :heating_at_p_star,
                :heating_consvar_at_z_star, :heating_composition_at_z_star, :heating_at_z_star,
                :reference_pressure_term_ACE, :reference_pressure_term_APE)
map_terms = (:conservative_variable, :composition, :AE, :ACE, :APE)

dir = mkpath(joinpath(@__DIR__, "output"))
interval = 2.5e-3                                # time between outputs [s]
function lock_outputs(model, label, reference_state)
    series = IntegralSeries(model, budget_terms; reference_state, file = joinpath(dir, "budget_$label.nc"))
    maps = Thinned(DataFile(joinpath(dir, "maps_$label.nc"), model, map_terms; reference_state), 40)
    video = Thinned(DiagnosticVideo(model, :conservative_variable), 40)
    return series, maps, video
end
an_series, an_maps, an_video = lock_outputs(an, "AN2D", an_lorenz)
fc_series, fc_maps, fc_video = lock_outputs(fc, "FC2D", fc_lorenz)
nothing #hide

# ## Running the models
#
# Each model runs for 20 s, the time for the currents to reach the end walls.

params = (; Nslice = 8000, slice_size = interval, dt_max = interval, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), params;
                  outputs = Outputs(an_series, an_maps, an_video), book = an_book)
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), params;
                    outputs = Outputs(fc_series, fc_maps, fc_video), book = fc_book)
nothing #hide

# The potential temperature, the two models side by side:

save(joinpath(dir, "thermohaline_lock_exchange.mp4"), an_video.output, fc_video.output)
nothing #hide

# ![](output/thermohaline_lock_exchange.mp4)
#
# ## Maps of the available energy
#
# `read_diagnostic` reads the maps back from the data files, each field with its halo, which `interior` strips. A
# video of the APE of each parcel, made with Makie's `record` from the maps: an `Observable` holds the frame number,
# and the heatmaps and titles follow it. The APE is largest where water is furthest from its height in the reference
# state.

read_maps(label, name) = read_diagnostic(joinpath(dir, "maps_$label.nc"), name)
APE_an, t_maps = read_maps("AN2D", :APE)
APE_fc, _ = read_maps("FC2D", :APE)
x, z = diagnostic_coordinates(an, :conservative_variable)     # the APE is on the cells too

frame = Observable(1)
fig = Figure()
APE_max = max(maximum(APE_an), maximum(APE_fc))
for (column, (label, APE)) in enumerate((("AN2D", APE_an), ("FC2D", APE_fc)))
    ax = Axis(fig[1, column]; xlabel = "x (m)", ylabel = "z (m)", width = 450, height = 225,
              title = lift(n -> "$label, t = $(round(t_maps[n]; digits = 1)) s", frame))
    heatmap!(ax, x, z, lift(n -> interior(domain, APE[:, :, n]), frame); colormap = :viridis, colorrange = (0, APE_max))
end
Colorbar(fig[1, 3]; colormap = :viridis, limits = (0, APE_max), label = "APE Π₂ (J kg⁻¹)")
resize_to_layout!(fig)
record(fig, joinpath(dir, "thermohaline_lock_exchange_APE.mp4"), eachindex(t_maps); framerate = 10) do n
    frame[] = n
end
nothing #hide

# ![](output/thermohaline_lock_exchange_APE.mp4)
#
# The maps of the APE and the ACE at the start, the middle and the end of the run, each row on its own colour scale.
# At the start, the APE is that of the two waters side by side, and FC2D also has the ACE of their compression; AN2D
# has none.

function read_map(label, name, n)
    field, times = read_maps(label, name)
    return interior(domain, field[:, :, n]), times[n]
end

fig = Figure(size = (1200, 1100))
rows = [(label, name) for label in ("AN2D", "FC2D") for name in (:APE, :ACE) if !(label == "AN2D" && name == :ACE)]
for (row, (label, name)) in enumerate(rows)
    maps = [read_map(label, name, n) for n in (1, 101, 201)]
    largest = max(maximum(maximum(first(m)) for m in maps), floatmin())
    for (column, (field, time)) in enumerate(maps)
        ax = Axis(fig[row, column]; title = "$label, $name, t = $(round(time; digits = 1)) s", aspect = DataAspect())
        heatmap!(ax, x, z, field; colormap = :viridis, colorrange = (0, largest))
        hidedecorations!(ax)
    end
    Colorbar(fig[row, 4]; colormap = :viridis, limits = (0, largest), label = "$name (J kg⁻¹)")
end

save(joinpath(dir, "thermohaline_lock_exchange_maps.png"), fig)
fig

# ## The energies of the tank
#
# `read_series` reads the integrals back. The total energy ``∫ρ(K + P)\,dV`` splits into the kinetic energy, the
# available energy and the background energy ``∫ρ(P - Π)\,dV``, which no motion can release.

an_budget, fc_budget = read_series(an_series.file), read_series(fc_series.file)
t = an_budget.times
nothing #hide

# The APE becomes kinetic energy as the currents run, and diffusion turns a little of it into background energy. In
# FC2D, the ACE and the kinetic energy also trade about 0.03 J m⁻¹ back and forth at the period of the sound, too fast
# to see here: the bands of their curves.

change(y) = y .- y[1]
fig = Figure(size = (900, 700))
for (row, (label, budget)) in enumerate((("AN2D", an_budget), ("FC2D", fc_budget)))
    v = budget.values
    ax = Axis(fig[row, 1]; title = label, ylabel = "change from t = 0 (J m⁻¹)", xlabel = row == 2 ? "time t (s)" : "")
    lines!(ax, t, change(v[:integrated_kinetic_energy]); label = "∫ρK")
    lines!(ax, t, change(v[:integrated_APE]); label = "∫ρΠ₂ (APE)")
    lines!(ax, t, change(v[:integrated_ACE]); label = "∫ρΠ₁ (ACE)")
    lines!(ax, t, change(v[:background_potential_energy]); label = "∫ρ(P - Π)")
    lines!(ax, t, change(v[:integrated_kinetic_energy] .+ v[:integrated_AE]); color = :black, linestyle = :dash,
           label = "∫ρ(K + Π)")
    row == 1 && axislegend(ax; position = :lb)
end

save(joinpath(dir, "thermohaline_lock_exchange_energies.png"), fig)
fig

# ## The ACE and the sound
#
# Over the first 0.1 s of FC2D, the ACE and the kinetic energy trade places three times: the sound, at about 30 Hz.
# In 20 s, it is hardly damped: the bands of the previous figure keep their width.

early = findall(<=(0.1), t)
fig = Figure(size = (900, 350))
ax_sound = Axis(fig[1, 1]; title = "FC2D, the first 0.1 s", xlabel = "time t (s)", ylabel = "change from t = 0 (J m⁻¹)")
fc_values = fc_budget.values
lines!(ax_sound, t[early], change(fc_values[:integrated_ACE])[early]; label = "∫ρΠ₁ (ACE)")
lines!(ax_sound, t[early], change(fc_values[:integrated_kinetic_energy])[early]; label = "∫ρK")
axislegend(ax_sound; position = :rt)

save(joinpath(dir, "thermohaline_lock_exchange_sound.png"), fig)
fig

# ## The budget of the APE
#
# We check the budget of the APE in time: its rate of change, from the differences of ``∫ρΠ_2`` between outputs,
# against the sum of the terms, averaged between the same outputs. The sound of FC2D makes the terms oscillate faster
# than the APE changes, so both sides are averaged over 0.25 s.

midpoint_average(r) = (r[1:end-1] .+ r[2:end]) ./ 2              # a rate between successive outputs
block_mean(y, n) = [sum(view(y, k:k+n-1)) / n for k in 1:n:length(y)-n+1]
n_block = round(Int, 0.25 / interval)

function APE_budget(budget)
    v, t = budget.values, budget.times
    rate = diff(v[:integrated_APE]) ./ diff(t)
    G_APE = .-(v[:heating_consvar_at_p_star] .- v[:heating_consvar_at_z_star]) .-
            (v[:heating_composition_at_p_star] .- v[:heating_composition_at_z_star]) .+
            (v[:heating_at_p_star] .- v[:heating_at_z_star])
    terms = (; C_APE = .-v[:conversion_APE], G_APE, R_APE = v[:reference_pressure_term_APE])
    return block_mean(rate, n_block), map(term -> block_mean(midpoint_average(term), n_block), terms),
           block_mean((t[1:end-1] .+ t[2:end]) ./ 2, n_block)
end

fig = Figure(size = (900, 700))
for (row, (label, budget)) in enumerate((("AN2D", an_budget), ("FC2D", fc_budget)))
    rate, terms, t_mean = APE_budget(budget)
    ax = Axis(fig[row, 1]; title = "$label: budget of ∫ρΠ₂ (APE), means over 0.25 s", ylabel = "W m⁻¹",
              xlabel = row == 2 ? "time t (s)" : "")
    lines!(ax, t_mean, rate; color = :black, label = "d/dt ∫ρΠ₂")
    lines!(ax, t_mean, terms.C_APE .+ terms.G_APE .+ terms.R_APE; color = :black, linestyle = :dot,
           label = "-∫C_APE + G_APE + ∫R_Π₂")
    lines!(ax, t_mean, terms.C_APE; label = "-∫C_APE")
    lines!(ax, t_mean, terms.G_APE; label = "G_APE")
    lines!(ax, t_mean, terms.R_APE; label = "∫R_Π₂")
    row == 1 && axislegend(ax; position = :rb)
end

save(joinpath(dir, "thermohaline_lock_exchange_APE_budget.png"), fig)
fig

# The rate of change and the sum of the terms lie on each other: the budget of the APE closes. Nearly all of the APE
# lost goes into kinetic energy; heat and salt change it a little.
#
# ## Generation by heat and salt
#
# Heat and salt diffuse at different rates, and change the available energy in different ways: the generation ``G``
# splits into the parts of heat, of salt and of the production of ``θ``,
#
# ```math
# G = \underbrace{-∫(Q_ϑ - Q^*_ϑ)\,dV}_\text{heat} \; \underbrace{- ∫(Q_q - Q^*_q)\,dV}_\text{salt}
#     + \underbrace{∫(Q - Q^*)\,dV}_\text{production of θ}.
# ```

fig = Figure(size = (900, 700))
for (row, (label, budget)) in enumerate((("AN2D", an_budget), ("FC2D", fc_budget)))
    v = budget.values
    G_heat = block_mean(.-v[:heating_consvar] .+ v[:heating_consvar_at_z_star], n_block)
    G_salt = block_mean(.-v[:heating_composition] .+ v[:heating_composition_at_z_star], n_block)
    G_θ = block_mean(v[:heating] .- v[:heating_at_z_star], n_block)
    t_mean = block_mean(budget.times, n_block)
    ax = Axis(fig[row, 1]; title = "$label: generation of available energy, means over 0.25 s", ylabel = "W m⁻¹",
              xlabel = row == 2 ? "time t (s)" : "")
    lines!(ax, t_mean, G_heat .+ G_salt .+ G_θ; color = :black, label = "G")
    lines!(ax, t_mean, G_heat; label = "heat")
    lines!(ax, t_mean, G_salt; label = "salt")
    lines!(ax, t_mean, G_θ; label = "production of θ")
    row == 1 && axislegend(ax; position = :rb)
end

save(joinpath(dir, "thermohaline_lock_exchange_generation.png"), fig)
fig

# Diffusion of heat destroys available energy, and diffusion of salt creates some, less; the part of the
# production of ``θ`` is negligible. The two models agree.
#
# ## The budget of the total energy
#
# Through all these exchanges, the total energy of each model is conserved: the residual of its budget, from the
# tendencies of the model at each output, is round-off.

for (label, budget) in (("AN2D", an_budget), ("FC2D", fc_budget))
    v = budget.values
    println("$label: AE = $(round(v[:integrated_AE][1]; sigdigits = 3)) J m⁻¹ at t = 0 ",
            "(ACE $(round(v[:integrated_ACE][1]; sigdigits = 3)), APE $(round(v[:integrated_APE][1]; sigdigits = 3))), ",
            "$(round(v[:integrated_AE][end]; sigdigits = 3)) J m⁻¹ at the end; largest |∫C| ",
            "$(round(maximum(abs, v[:conversion]); sigdigits = 3)) W m⁻¹, largest residual of the energy budget ",
            "$(round(maximum(abs, v[:integrated_budget_residual]); sigdigits = 2)) W m⁻¹")
end
