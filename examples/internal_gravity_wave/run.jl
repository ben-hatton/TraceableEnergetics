# # A standing internal gravity wave
#
# This is the second example. A stably stratified fluid, displaced from rest, oscillates at a frequency set by its
# stratification and by the shape of the displacement: an internal gravity wave. We excite one standing mode in a closed
# tank, in both models of this project, the fully compressible model FC2D and the anelastic model AN2D, and compare the
# frequency of each with the dispersion relation of the grid. Both models start from the same state at rest, because
# AN2D takes its reference profile from FC2D's state at rest. This example demonstrates
#
#   * how to build AN2D's reference profile from FC2D's state at rest,
#   * how to start a flow from a mass streamfunction, the same in both models,
#   * how to compute the buoyancy frequency from the thermodynamics of the fluid,
#   * how a C-grid changes the dispersion relation of gravity waves,
#   * how to record videos of a run, and make one from its data files,
#   * the sound waves that FC2D carries on top of the gravity wave, and AN2D filters.
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/internal_gravity_wave/run.jl
# ```
#
# It takes about two minutes.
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
using CairoMakie                   # figures

# ## The fluid
#
# The binary fluid of the first example, whose specific volume is
#
# ```math
# v = v_0 \left[1 + α_T \left(1 + γ (p - p_0)\right) (θ - T_0) - α_q (q - q_0) - α_p (p - p_0)
#     + \tfrac{1}{2} α_{TT} (θ - T_0)^2\right],
# ```
#
# but without cabbeling (``α_{TT} = 0``) or thermobaricity (``γ = 0``). The thermal expansion is then the same at
# every temperature, so that a uniform gradient of potential temperature gives a uniform stratification. With
# cabbeling, the 2.5 K across the tank would change the expansion, and the stratification, by 12 %.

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
    α_TT = 0.0,                    # cabbeling [K⁻²]
    γ    = 0.0))                   # thermobaricity [Pa⁻¹]

# ## The tank, the grid and the walls
#
# The tank of the first example, 1 m wide and 0.5 m deep, now with 32 × 16 square cells, periodic in ``x``, and closed
# by walls at the bottom and the top that let no heat or salt through and exert no stress.

space = Tank2D(Lx = 1.0, Lz = 0.5, g = 10.0)
domain = Box2D(Mx = 32, Mz = 16, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed)
nothing #hide

# ## The fully compressible model
#
# The wave should keep its energy, so there is no diffusion of heat or salt (a stratified column between insulating
# walls is at rest only without diffusion), and the viscosity is that of water, ``μ = 10^{-3}`` Pa s, which damps the
# wave by 2 % over the run.

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = 0.0, k_q = 0.0),
    viscosity_scheme = ViscosityScheme(dyn_visc = 1e-3))          # dynamic viscosity [Pa s]

fc = FC2D(physics)
nothing #hide

# ## The state at rest
#
# The potential temperature increases upward by 2.5 K across the tank, and the composition is uniform:

dθdz = 5.0                       # vertical gradient of the potential temperature [K m⁻¹]
θ(x, z) = T0 + dθdz * z
q(x, z) = q0
nothing #hide

# In FC2D this is a state at rest once its density is in hydrostatic balance with its tracers, as
# `balanced_density` makes it, with the pressure `pref` at the bottom of each column:

ρ_rest = CFCompressible.balanced_density(fc; consvar = θ, q, pref = p0)
nothing #hide

# ## The anelastic model, about FC2D's state at rest
#
# AN2D needs a reference profile: a density ``ρ_R(z)`` and a pressure ``p_R(z)`` in hydrostatic balance with it,
# ``∂_z p_R = -g ρ_R``. The first example used a uniform ρ0. Here AN2D takes the density of FC2D's state at rest, one
# column of it, from the bottom up, with the same pressure p0 at the bottom. The two models then describe the same
# fluid at rest: AN2D's buoyancy ``b = g (ρ_R v(p_R, θ, q) - 1)`` vanishes at rest, up to the difference between the
# hydrostatic balances of the two grids, of order ``Δz^2``.

ρ_R = interior(domain, ρ_rest)[1, :]        # the interior cells of the first column, from the bottom [kg m⁻³]
an_reference = AnelasticReference(domain, space, ρ_R; pref = p0)

an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(), anelastic_reference = an_reference,
          gauge_offset = 0.0))
nothing #hide

# ## The buoyancy frequency
#
# A parcel lifted by ``ξ`` keeps its potential temperature and composition, and finds itself lighter than its
# surroundings by ``ξ \, ∂_z θ \, ∂v/∂θ`` in specific volume. The restoring force makes it oscillate at the buoyancy
# frequency ``N``,
#
# ```math
# N^2 = \frac{g}{v} \left(\frac{∂v}{∂θ}\right)_{p, q} \frac{∂θ}{∂z} ≈ g α_T \frac{∂θ}{∂z}.
# ```
#
# ClimFluids gives the specific volume and its derivatives as functions of chosen variables, here the pressure, the
# conservative variable and the composition. We evaluate them at the pressure ``p_R`` of each level of AN2D:

z_cells = ((1:16) .- 0.5) .* fc.dz                    # heights of the cell centres [m]
p_R = an_reference.p_R[2:end-1]                       # p_R at the cell centres, without the halo [Pa]
function N²(p, z)
    v, _, ∂v∂θ, _ = fluid(:p, :consvar, :q).volume_functions(p, θ(0, z), q0)
    return space.g / v * ∂v∂θ * dθdz
end
N²_levels = N².(p_R, z_cells)
N_wave = sqrt(sum(N²_levels) / length(N²_levels))     # the mean over the column [s⁻¹]

# Here ``∂v/∂θ = v_0 α_T`` everywhere, so ``N^2`` varies over the column as ``1/v`` does, by 0.5 %: the specific
# volume grows upward, with the potential temperature and as the pressure falls. Its mean is about 0.1 s⁻¹, a period
# of a minute.

println("N² from ", round(minimum(N²_levels); sigdigits = 5), " to ", round(maximum(N²_levels); sigdigits = 5),
        " s⁻², against g α_T ∂θ/∂z = ", space.g * fluid.α_T * dθdz, " s⁻²")

# ## The wave
#
# The wave starts at its largest velocity, with the stratification undisturbed. Its velocity is that of a mass
# streamfunction ``ψ``, ``ρ u = ∂_z ψ`` and ``ρ w = -∂_x ψ``, here one mode of the tank,
#
# ```math
# ψ = -ψ_0 \sin(k X) \sin(m Z), \qquad k = 2π / L_x, \qquad m = π / L_z,
# ```
#
# zero at the walls, so that no fluid goes through them. Its vertical velocity is
# ``w = (k ψ_0 / ρ) \cos(k x) \sin(m z)``, rising at ``x = 0`` and sinking at ``x = L_x / 2``. `perturbation_velocity`
# turns ``ψ`` into velocities on the faces of the grid, whose mass flux has no divergence in any cell, in either model:
# AN2D divides by its reference density, and FC2D by the density of its state. The vertical velocity is
# ``w_0 = k ψ_0 / ρ_0 = 10^{-4}`` m s⁻¹: the parcels move by about 1 mm, small enough for the wave to stay linear.

k, m = 2π / space.Lx, π / space.Lz       # wavenumbers [m⁻¹]
w0 = 1e-4                                # amplitude of the vertical velocity [m s⁻¹]
ψ0 = ρ0 * w0 / k                         # amplitude of the mass streamfunction [kg m⁻¹ s⁻¹]
ψ(X, Z) = -ψ0 * sin(k * X) * sin(m * Z)

an_state = CFAnelastics.initialize(an; consvar = θ, q, velocity = perturbation_velocity(an, ψ))
fc_state = CFCompressible.initialize(fc; density = ρ_rest, consvar = θ, q,
                                     velocity = perturbation_velocity(fc, ψ; density = ρ_rest))
nothing #hide

# ## The dispersion relation
#
# In a fluid of uniform ``N``, without sound, a mode of wavenumbers ``(k, m)`` oscillates at
#
# ```math
# ω = N \frac{k}{\sqrt{k^2 + m^2}}.
# ```
#
# The grid changes this in two ways. Centred differences over a cell of width ``Δ`` see a wavenumber ``k`` as
#
# ```math
# \hat k = \frac{2}{Δ} \sin\left(\frac{k Δ}{2}\right),
# ```
#
# and the buoyancy, which lives at the cell centres, is averaged onto the faces where ``w`` lives, and back: the
# averages of a mode ``\sin(m z)`` multiply it by ``\cos(m Δz / 2)`` each. On the grid,
#
# ```math
# ω = N \cos\left(\frac{m Δz}{2}\right) \frac{\hat k}{\sqrt{\hat k^2 + \hat m^2}}.
# ```
#
# Here ``\hat k / k`` and ``\hat m / m`` are equal, as the cells are square, so only the averaging changes ω, by 0.5 %.
# This is the relation of a uniform ``N``; ours varies by 0.5 % over the column, and we use its mean.

k̂(k, Δ) = 2 / Δ * sin(k * Δ / 2)
ω_continuum = N_wave * k / sqrt(k^2 + m^2)
ω_grid = N_wave * cos(m * fc.dz / 2) * k̂(k, fc.dx) / sqrt(k̂(k, fc.dx)^2 + k̂(m, fc.dz)^2)
period = 2π / ω_grid                     # about 89 s

# FC2D also carries sound, but sound changes the frequency of gravity waves only by a fraction
# ``N^2 m^2 / (c^2 (k^2 + m^2)^2) ≈ 3 × 10^{-8}`` here, with ``c ≈ 32`` m s⁻¹ the speed of sound: the two models
# should oscillate at the same frequency.
#
# ## Running the models
#
# Each run writes the vertical velocity to a `DataFile` every 0.5 s for three periods, and records a video of it,
# `DiagnosticVideo`, keeping one frame in four (`Thinned`): a frame every 2 s.
#
# The time scheme, RK4, also changes the frequency a little, by a fraction ``(ω Δt)^4 / 120`` with ``Δt`` the time
# step. AN2D has no sound, and could take steps of 25 s; we limit them to `dt_max = 0.25` s, where this fraction is
# below 10⁻⁹. FC2D takes steps short enough to resolve sound, of about 1 ms.

dir = mkpath(joinpath(@__DIR__, "output"))
an_file, fc_file = joinpath(dir, "wave_AN2D.nc"), joinpath(dir, "wave_FC2D.nc")
an_video = Thinned(DiagnosticVideo(an, :w), 4)
fc_video = Thinned(DiagnosticVideo(fc, :w), 4)

params = (; Nslice = 540, slice_size = 0.5, dt_max = 0.25, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), params;
                  outputs = Outputs(DataFile(an_file, an, (:w,)), an_video), book = diagnostics(an))
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), params;
                    outputs = Outputs(DataFile(fc_file, fc, (:w,)), fc_video), book = diagnostics(fc))
nothing #hide

# The two videos side by side, with a colour scale centred on zero: the fluid rises on one side of the tank and sinks
# on the other, then the other way round. The two models look the same.

save(joinpath(dir, "internal_gravity_wave.mp4"), an_video.output, fc_video.output;
     colormap = :balance, colorrange = (-w0, w0))
nothing #hide

# ![](output/internal_gravity_wave.mp4)
#
# ## The frequency
#
# We measure the wave by projecting ``w`` onto the shape of the mode, ``\cos(k x) \sin(m z)``, at each output. `interior`
# strips the halo from each field; for ``w`` it keeps the faces on both walls, where ``w = 0``.

x_w, z_w = diagnostic_coordinates(an, :w)
shape = cos.(k .* x_w) .* sin.(m .* z_w')
function amplitude(file)
    w, t = read_diagnostic(file, :w)
    a = [sum(interior(domain, w[:, :, n]) .* shape) / sum(shape .^ 2) for n in eachindex(t)]
    return a, t
end
a_an, t = amplitude(an_file)
a_fc, _ = amplitude(fc_file)
nothing #hide

# The frequency follows from the times at which the amplitude changes sign, interpolated linearly between outputs:
# successive zeros are half a period apart.

function frequency(a, t)
    zeros = [t[n] - a[n] * (t[n+1] - t[n]) / (a[n+1] - a[n]) for n in 1:length(a)-1 if a[n] * a[n+1] < 0]
    return π * (length(zeros) - 1) / (zeros[end] - zeros[1])
end
ω_an, ω_fc = frequency(a_an, t), frequency(a_fc, t)

# Both models oscillate at the frequency of the grid to a few parts in a million, and 0.5 % below the frequency of the
# continuum: the difference is the averaging of the buoyancy between cells and faces.

for (name, ω) in (("AN2D", ω_an), ("FC2D", ω_fc))
    println("$name: ω = $(round(ω; sigdigits = 6)) s⁻¹, relative to the grid's ",
            round(ω / ω_grid - 1; sigdigits = 1), ", to the continuum's ", round(ω / ω_continuum - 1; sigdigits = 2))
end

# The amplitude of the mode in both models (FC2D at every fourth output), against the oscillation at the frequency of
# the grid:

fig = Figure(size = (900, 400))
ax = Axis(fig[1, 1]; xlabel = "time t (s)", ylabel = "amplitude of w (m s⁻¹)")
lines!(ax, t, a_an; label = "AN2D")
scatter!(ax, t[1:4:end], a_fc[1:4:end]; markersize = 5, color = Makie.wong_colors()[2], label = "FC2D")
lines!(ax, t, w0 .* cos.(ω_grid .* t); color = :black, linestyle = :dash, linewidth = 1,
       label = "w₀ cos(ω t), ω of the grid")
Legend(fig[0, 1], ax; orientation = :horizontal, framevisible = false)

save(joinpath(dir, "internal_gravity_wave.png"), fig)
fig

# ## The sound on top of the wave
#
# FC2D carries sound, which AN2D filters out. Its periods are tens of milliseconds, far too short for outputs every
# 0.5 s. So we run both models again from the same initial state, for a quarter of a second, and write ``w`` every
# 0.5 ms. Each model's step is then at most 0.5 ms, one step per output.

an_state = CFAnelastics.initialize(an; consvar = θ, q, velocity = perturbation_velocity(an, ψ))
fc_state = CFCompressible.initialize(fc; density = ρ_rest, consvar = θ, q,
                                     velocity = perturbation_velocity(fc, ψ; density = ρ_rest))
an_sound_file, fc_sound_file = joinpath(dir, "sound_AN2D.nc"), joinpath(dir, "sound_FC2D.nc")

sound_params = (; Nslice = 500, slice_size = 5e-4, dt_max = 5e-4, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), sound_params;
                  outputs = Outputs(DataFile(an_sound_file, an, (:w,))), book = diagnostics(an))
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), sound_params;
                    outputs = Outputs(DataFile(fc_sound_file, fc, (:w,))), book = diagnostics(fc))
nothing #hide

# The difference between the two models, ``w_\text{FC2D} - w_\text{AN2D}``, is FC2D's sound. It is not a diagnostic of
# either model, so we make its video ourselves, from the data files, with Makie's `record`: an `Observable` holds the
# frame number, the heatmap and the title follow it, and `record` steps it through the first 0.05 s.

w_an_sound, t_sound = read_diagnostic(an_sound_file, :w)
w_fc_sound, _ = read_diagnostic(fc_sound_file, :w)
sound = [interior(domain, w_fc_sound[:, :, n] .- w_an_sound[:, :, n]) for n in eachindex(t_sound)]

frame = Observable(1)
fig = Figure()
ax = Axis(fig[1, 1]; xlabel = "x (m)", ylabel = "z (m)", width = 600, height = 300,
          title = lift(n -> "FC2D - AN2D, t = $(round(1000 * t_sound[n]; digits = 1)) ms", frame))
limit = maximum(maximum(abs, f) for f in sound)
hm = heatmap!(ax, x_w, z_w, lift(n -> sound[n], frame); colormap = :balance, colorrange = (-limit, limit))
Colorbar(fig[1, 2], hm; label = "w (m s⁻¹)")
resize_to_layout!(fig)
record(fig, joinpath(dir, "internal_gravity_wave_sound.mp4"), 1:100; framerate = 20) do n
    frame[] = n
end
nothing #hide

# ![](output/internal_gravity_wave_sound.mp4)
#
# The sound is a standing wave of the tank: the horizontal wavelength of the gravity wave, and two half-wavelengths in
# the vertical, ``w ∝ \cos(k x) \sin(2 m z)``. We measure it as we measured the gravity wave, by projecting onto that
# shape.

sound_shape = cos.(k .* x_w) .* sin.(2m .* z_w')
a_sound = [sum(f .* sound_shape) / sum(sound_shape .^ 2) for f in sound]
nothing #hide

# A sound wave of wavenumbers ``(k, 2m)`` oscillates at ``ω = c \sqrt{k^2 + (2m)^2}``, and on the grid at
# ``ω = c \sqrt{\hat k^2 + \widehat{2m}^2}``. The squared speed of sound ``c^2`` is a function of the state of the
# fluid, which ClimFluids gives in terms of the pressure, the temperature and the composition; we take its mean over
# the levels of the column. The sound oscillates about a mean of its own, so we measure its frequency from the zeros of
# the amplitude minus its mean.

T_levels = [fluid(:p, :consvar, :q).temperature(p, θ(0, z), q0) for (p, z) in zip(p_R, z_cells)]
c² = sum(fluid(:p, :T, :q).sound_speed2.(p_R, T_levels, q0)) / length(p_R)
ω_sound = sqrt(c²) * sqrt(k̂(k, fc.dx)^2 + k̂(2m, fc.dz)^2)
a_mean = sum(a_sound) / length(a_sound)
ω_sound_measured = frequency(a_sound .- a_mean, t_sound)

println("sound: c = $(round(sqrt(c²); sigdigits = 4)) m s⁻¹, ω = $(round(ω_sound_measured; sigdigits = 5)) s⁻¹, ",
        "against c |k̂| = $(round(ω_sound; sigdigits = 5)) s⁻¹; amplitude ",
        round(maximum(abs, a_sound .- a_mean); sigdigits = 2), " m s⁻¹, against w₀ = $w0 m s⁻¹")

# The sound has the frequency of its mode, about 70 Hz, and an amplitude of 3 × 10⁻⁵ of the wave's: its energy is
# about 10⁻⁹ of the wave's. FC2D carries the same gravity wave as AN2D, with a little sound on top.

fig = Figure(size = (900, 350))
ax = Axis(fig[1, 1]; xlabel = "time t (s)", ylabel = "FC2D - AN2D (m s⁻¹)",
          title = "the sound in FC2D: the mode cos(kx) sin(2mz) of the difference of w")
lines!(ax, t_sound, a_sound; color = :black)
hlines!(ax, a_mean; color = :black, linestyle = :dash, linewidth = 1)

save(joinpath(dir, "internal_gravity_wave_sound.png"), fig)
fig
