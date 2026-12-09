# # A shear layer rolling up: the Kelvin–Helmholtz instability
#
# This is the third example. Two layers of fluid slide past each other, the upper one moving to the right and the lower
# one to the left, with warmer water above. A small wave on the interface grows, as the shear feeds it faster than the
# stratification can restore it, and rolls up into billows: the Kelvin–Helmholtz instability. We find the wave that
# grows fastest from the linear stability of the layer (the Taylor–Goldstein equation), start both models of this
# project, the fully compressible model FC2D and the anelastic model AN2D, from the layer and that wave, watch them roll
# up side by side, and compare the growth of the wave with the linear prediction. This example demonstrates
#
#   * how to start a flow from a mean shear plus a perturbation of mass streamfunction (`mean_flow`,
#     `perturbation_velocity`),
#   * how to find the fastest-growing wave of a shear layer, from its linear stability and by a power method with
#     the model, and size the tank to it,
#   * the buoyancy frequency that each model sees, with tools/stratification.jl,
#   * how to choose the grid and the viscosity so that the billows are resolved,
#   * how to record a video of any diagnostic of each model, and show the two models side by side
#     (`DiagnosticVideo`),
#   * how to measure a growth rate from the outputs.
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/kelvin_helmholtz/run.jl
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

# ## The shear layer
#
# In a tank 0.5 m deep, the velocity changes by ``Δu`` across a layer of thickness ``δ`` at mid-depth, and the potential
# temperature by ``Δθ`` across the same layer:
#
# ```math
# u(z) = \frac{Δu}{2} \tanh\left(\frac{z - L_z/2}{δ}\right), \qquad
# θ(z) = T_0 + \frac{Δθ}{2} \tanh\left(\frac{z - L_z/2}{δ}\right).
# ```
#
# The composition is uniform. The thickness, the jumps and the depth are free parameters.

Lz, g = 0.5, 10.0                 # depth of the tank [m] and gravity [m s⁻²]
δ = 0.05                          # thickness of the shear layer [m]
Δu, Δθ = 0.2, 0.5                 # jumps of velocity [m s⁻¹] and of potential temperature [K]

u(z) = Δu / 2 * tanh((z - Lz / 2) / δ)
θ(x, z) = T0 + Δθ / 2 * tanh((z - Lz / 2) / δ)
q(x, z) = q0
nothing #hide

# The stratification resists the shear. The gradient Richardson number ``Ri = N^2 / (∂_z u)^2`` compares the buoyancy
# frequency with the shear; at the centre of the layer, where it is smallest, it is about
#
# ```math
# Ri_0 = \frac{2 g α_T Δθ δ}{Δu^2},
# ```
#
# and the layer can be unstable only if ``Ri_0 < 1/4`` (Miles and Howard). Here ``Ri_0 ≈ 0.0025``: the warm water
# above barely resists, and the temperature mostly shows where the fluid goes.

Ri0 = 2 * g * fluid.α_T * Δθ * δ / Δu^2

# ## The resolution
#
# The billows draw the layer into filaments, which thin until viscosity and diffusion stop them. The grid must resolve
# them, or the fields show wiggles of the size of a cell. With 64 cells across the depth, ``δ`` spans 6.4 cells, and a
# viscosity ``ν = 2 × 10^{-5}`` m² s⁻¹ keeps the filaments wider than a cell: the Reynolds number of the layer is
# ``Re = (Δu/2) δ / ν = 250``. Heat diffuses at the same rate.

Mz = 64                           # cells across the depth
dz = Lz / Mz                      # size of the cells [m]
ν = κ = 2e-5                      # kinematic viscosity and diffusivity of heat and salt [m² s⁻¹]
Re = Δu / 2 * δ / ν

# ## The fastest-growing wave
#
# A small wave ``w = \hat w(z) e^{i k x + σ t}`` on the layer obeys the linearised equations of a Boussinesq fluid, the
# Taylor–Goldstein equation with viscosity and diffusion. With ``b = \hat b(z) e^{i k x + σ t}`` the buoyancy and
# ``\mathcal{L} = ∂_z^2 - k^2``,
#
# ```math
# \begin{aligned}
# σ \mathcal{L} \hat w &= -i k \bar u \mathcal{L} \hat w + i k \bar u'' \hat w - k^2 \hat b + ν \mathcal{L}^2 \hat w, \\
# σ \hat b &= -i k \bar u \hat b - N^2 \hat w + κ \mathcal{L} \hat b,
# \end{aligned}
# ```
#
# with ``\hat w = ∂_z^2 \hat w = 0`` on the free-slip walls and ``∂_z \hat b = 0`` on the insulating walls. On the grid
# of the models, ``\hat w`` on the w-faces and ``\hat b`` on the cells, with centred differences, this is an eigenvalue
# problem for ``σ``: the growth rate of the wave is the largest real part of its eigenvalues. The file
# taylor\_goldstein.jl beside this script solves it (`taylor_goldstein`).
#
# The profiles are those of the layer at the centres of the cells of a column, and their derivatives are differences
# on the grid.

include(joinpath(@__DIR__, "taylor_goldstein.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "stratification.jl"))   # buoyancy frequency, hydrostatic pressure

z_cells = ((1:Mz) .- 1 / 2) .* dz
ū, θ̄, q̄ = u.(z_cells), θ.(0, z_cells), q.(0, z_cells)
nothing #hide

# The two models see different buoyancy frequencies. A parcel lifted across a face keeps ``θ`` and ``q``, and the
# difference of its specific volume from that of its surroundings pulls it back. AN2D evaluates the specific volume at
# its reference pressure ``p_R = p_0 - ρ_0 g z``, and its buoyancy is ``b = g (ρ_0 v - 1)``; FC2D evaluates it at the
# pressure ``p`` of its state at rest, in hydrostatic balance, and its buoyancy is that of ``1/v``:
#
# ```math
# N^2_\text{AN2D} = g ρ_0 \left(\frac{∂v}{∂θ} ∂_z θ + \frac{∂v}{∂q} ∂_z q\right)_{p_R}, \qquad
# N^2_\text{FC2D} = \frac{g}{v} \left(\frac{∂v}{∂θ} ∂_z θ + \frac{∂v}{∂q} ∂_z q\right)_{p}.
# ```
#
# The terms in ``∂_z q`` are zero here, as the composition is uniform. `buoyancy_frequency2_profile`, of
# tools/stratification.jl, computes both on the faces between the cells, with the derivatives of ``v`` from ClimFluids,
# and `hydrostatic_pressure` the pressure of FC2D.

p_R = p0 .- ρ0 * g .* z_cells
p_FC = hydrostatic_pressure(fluid, g, θ̄, q̄, dz; pref = p0)
profiles = (an = (; ū, N² = buoyancy_frequency2_profile(fluid, g, p_R, θ̄, q̄, dz; ρ_b = ρ0)),
            fc = (; ū, N² = buoyancy_frequency2_profile(fluid, g, p_FC, θ̄, q̄, dz)))

relative_difference = extrema(profiles.fc.N² ./ profiles.an.N² .- 1)

# The pressure of FC2D falls from p0 at the bottom, so its specific volume ``v`` exceeds ``1/ρ_0`` by up to the
# compressibility of the fluid over the depth of the tank, ``α_p ρ_0 g L_z = 0.5\,\%``: FC2D's ``N^2`` is smaller than
# AN2D's by up to 0.5 %.
#
# The growth rate over a range of wavelengths, for each model:

dir = mkpath(joinpath(@__DIR__, "output"))
ks = range(0.1, 1.0, 46) ./ δ
σs = map(p -> [taylor_goldstein(k, p, ν, κ, dz).σ for k in ks], profiles)
k = ks[argmax(σs.an)]                                     # wavenumber of the fastest wave [m⁻¹]
stability = map(p -> taylor_goldstein(k, p, ν, κ, dz), profiles)
println("fastest wave: k δ = $(round(k * δ; digits = 2)) for AN2D, $(round(ks[argmax(σs.fc)] * δ; digits = 2)) for ",
        "FC2D; σ = $(round(stability.an.σ; sigdigits = 5)) s⁻¹ for AN2D, $(round(stability.fc.σ; sigdigits = 5)) s⁻¹ for FC2D")

fig = Figure(size = (700, 350))
ax = Axis(fig[1, 1]; xlabel = "k δ", ylabel = "growth rate σ (s⁻¹)")
lines!(ax, ks .* δ, σs.an; label = "AN2D")
lines!(ax, ks .* δ, σs.fc; linestyle = :dash, label = "FC2D")
scatter!(ax, [k * δ], [stability.an.σ]; color = :black)
axislegend(ax; position = :cb)

save(joinpath(dir, "kelvin_helmholtz_stability.png"), fig)
fig

# The fastest wave has ``kδ ≈ 0.46``, a wavelength of about 14 δ, in both models.
#
# ## The tank, the grid and the walls
#
# The tank holds two wavelengths of the fastest wave, and is periodic in ``x``, between walls at the bottom and the top
# that let no heat or salt through and exert no stress. The cells are square.

Lx = 2 * 2π / k
Mx = round(Int, Lx / dz)
space = Tank2D(; Lx, Lz, g)
domain = Box2D(; Mx, Mz, Hx = 1, Hz = 1, boundary = (Periodic, Bounded))

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; bottom = closed, top = closed)
nothing #hide

# ## The models
#
# AN2D is built about the uniform density ρ0, with the pressure p0 at the bottom.

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = κ, k_q = κ),   # diffusivities of heat and salt [m² s⁻¹]
    viscosity_scheme = ViscosityScheme(dyn_visc = ρ0 * ν))        # dynamic viscosity [Pa s]

fc = FC2D(physics)
an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
          anelastic_reference = AnelasticReference(domain, space, ρ0; pref = p0), gauge_offset = 0.0))
nothing #hide

# ## The fastest wave, found by the model
#
# The model can find the fastest wave itself, by the power method of the Kelvin–Helmholtz example of
# [Oceananigans](https://github.com/CliMA/Oceananigans.jl/blob/main/examples/kelvin_helmholtz_instability.jl): start
# from a small random perturbation of the layer, let it grow for a time ``Δτ``, scale it back down, and repeat. Each
# wave grows by ``e^{σ Δτ}`` per run, so the fastest one soon dominates, and the growth of the kinetic energy of the
# perturbation, ``E_1 / E_0 = e^{2 σ Δτ}``, gives its rate.
#
# Oceananigans keeps the layer as a background that does not change. Here the layer is part of the state of the model,
# and viscosity spreads it during each run. So we run the layer alone for ``Δτ`` too, and take the perturbation as the
# difference between the two runs. The state of AN2D is a named tuple of arrays, `(; m, u, w)`, and `loop` advances it
# in place, so we run copies.

Δτ = 2.0                                                          # duration of each run [s]
power_params = (; Nslice = 1, slice_size = Δτ, dt_max = 0.05, cfl = 0.9)
layer = CFAnelastics.initialize(an; consvar = θ, q, velocity = mean_flow(an, u))
layer_after = CFAnelastics.loop(deepcopy(layer), an, CFTimeSchemes.RungeKutta4(an), power_params)

combine(a, b, c) = map((x, y) -> x .+ c .* y, a, b)               # a + c b, field by field
perturbation_energy(p) = ρ0 / 2 * (sum(abs2, interior(domain, p.u)) + sum(abs2, interior(domain, p.w))) * dz^2
rescale(p; target = 1e-8) = map(x -> sqrt(target / perturbation_energy(p)) .* x, p)   # to E = target [J m⁻¹]

noisy = CFAnelastics.initialize(an; consvar = θ, q,
                                velocity = mean_flow(an, u) .+ perturbation_velocity(an, noise(an; amplitude = 1.0)))
perturbation = combine(noisy, layer, -1)
σ_power = Float64[]
while length(σ_power) < 2 || abs(σ_power[end] / σ_power[end-1] - 1) > 1e-3
    global perturbation = rescale(perturbation)
    after = CFAnelastics.loop(combine(layer, perturbation, 1), an, CFTimeSchemes.RungeKutta4(an), power_params)
    grown = combine(after, layer_after, -1)
    push!(σ_power, log(perturbation_energy(grown) / perturbation_energy(perturbation)) / 2Δτ)
    global perturbation = grown
end
nothing #hide

# The growth rate converges in about fifteen runs. The wave it finds is the fastest wave of the linear stability: two
# wavelengths across the tank, with the same shape ``|\hat w(z)|``.

x_w, z_w = diagnostic_coordinates(an, :w)
mode(w, n) = vec(transpose(exp.(-2π * im * n / Lx .* x_w)) * interior(domain, w))     # Fourier mode n of w on each level
n_power = argmax([sum(abs2, mode(perturbation.w, n)) for n in 1:5])
println("power method: $(length(σ_power)) runs, σ = $(round(σ_power[end]; sigdigits = 4)) s⁻¹, $n_power wavelengths ",
        "across the tank; linear stability of AN2D: σ = $(round(stability.an.σ; sigdigits = 4)) s⁻¹, 2 wavelengths")

ŵ_power = abs.(mode(perturbation.w, 2))
fig = Figure(size = (900, 400))
ax = Axis(fig[1, 1]; xlabel = "run", ylabel = "growth rate σ (s⁻¹)", title = "the power method")
scatterlines!(ax, σ_power; label = "power method")
hlines!(ax, stability.an.σ; color = :black, linestyle = :dash, label = "linear stability")
axislegend(ax; position = :rb)
ax = Axis(fig[1, 2]; xlabel = "|ŵ| (scaled)", ylabel = "z (m)", title = "the shape of the fastest wave")
lines!(ax, abs.(stability.an.ŵ) ./ maximum(abs, stability.an.ŵ), z_w; label = "linear stability")
scatter!(ax, ŵ_power ./ maximum(ŵ_power), z_w; markersize = 5, color = Makie.wong_colors()[2], label = "power method")
axislegend(ax; position = :rt)

save(joinpath(dir, "kelvin_helmholtz_power_method.png"), fig)
fig

# The power method finds a rate 2.6 % below that of the linear stability, 0.340 s⁻¹ against 0.349 s⁻¹. The linear
# problem freezes the layer, but in the runs viscosity spreads it, and a thicker layer grows its waves more slowly:
# solved on the profiles of the layer alone after 2 s, the linear problem gives 0.338 s⁻¹. The rate of the power
# method lies between the two, the rates at the start and at the end of each run; with ``Δτ = 10`` s it falls to
# 0.319 s⁻¹. Here we keep the wave of the linear stability, whose shape the power method confirms, to start the models.
#
# ## The perturbation
#
# The models start from the fastest wave itself, with ``\hat w`` from the eigenvalue problem, scaled to a vertical
# velocity of at most ``w_0 = 10^{-4}`` m s⁻¹, 2000 times smaller than the jump of velocity, so that the wave stays
# linear while it grows tenfold. Its mass streamfunction, with ``ρ u = ∂_z ψ`` and ``ρ w = -∂_x ψ``, is
#
# ```math
# ψ = \mathrm{Re}\left(\frac{i ρ_0 \hat w(Z)}{k} e^{i k X}\right),
# ```
#
# with ``\hat w`` of each model at the height ``Z`` of each corner of the grid, that of a w-face, and zero on the walls.
# Each model's velocity is the mean shear, `mean_flow`, plus the velocity of ``ψ``, `perturbation_velocity`,
# whose mass flux has no divergence on the grid, for AN2D's reference density and for FC2D's density. FC2D's density is
# in hydrostatic balance with the temperature, as in the previous examples.

w0 = 1e-4                                            # largest vertical velocity of the wave [m s⁻¹]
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

# ## Running the models
#
# Each model runs for 25 s, and writes its vertical velocity to a `DataFile` every 0.25 s. A `DiagnosticVideo` records
# a frame of any diagnostic of the model at the same times; here, the potential temperature, the model's conservative
# variable, and the vorticity. `diagnostic_info(an)` lists the diagnostics.

an_file, fc_file = joinpath(dir, "kelvin_helmholtz_AN2D.nc"), joinpath(dir, "kelvin_helmholtz_FC2D.nc")
an_videos = (θ = DiagnosticVideo(an, :conservative_variable), ζ = DiagnosticVideo(an, :vorticity))
fc_videos = (θ = DiagnosticVideo(fc, :conservative_variable), ζ = DiagnosticVideo(fc, :vorticity))

params = (; Nslice = 100, slice_size = 0.25, dt_max = 0.05, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), params;
                  outputs = Outputs(DataFile(an_file, an, (:w,)), an_videos...), book = diagnostics(an))
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), params;
                    outputs = Outputs(DataFile(fc_file, fc, (:w,)), fc_videos...), book = diagnostics(fc))
nothing #hide

# The potential temperature of the two models, side by side: the wave grows, the warm water above is drawn down and
# the cold water below up, and two billows roll up.

save(joinpath(dir, "kelvin_helmholtz.mp4"), an_videos.θ, fc_videos.θ)
nothing #hide

# ![](output/kelvin_helmholtz.mp4)
#
# The vorticity ``ζ = ∂_z u - ∂_x w``, with a colour scale centred on zero: the shear layer is a sheet of vorticity,
# which gathers into the cores of the billows.

ζ_max = maximum(maximum(abs, f) for f in an_videos.ζ.frames)
save(joinpath(dir, "kelvin_helmholtz_vorticity.mp4"), an_videos.ζ, fc_videos.ζ;
     colormap = :balance, colorrange = (-ζ_max, ζ_max))
nothing #hide

# ![](output/kelvin_helmholtz_vorticity.mp4)
#
# ## The growth rate
#
# We measure the wave by the amplitude of its Fourier mode in ``x``, ``\hat w(z) = \frac{1}{L_x} \int w \, e^{-ikx} dx``,
# summed over the levels: ``A = \left(\sum_z |\hat w(z)|^2\right)^{1/2}``.

function amplitude(file)
    w, t = read_diagnostic(file, :w)
    phase = exp.(-im * k .* x_w) ./ length(x_w)
    A = [sqrt(sum(abs2, transpose(phase) * interior(domain, w[:, :, n]))) for n in eachindex(t)]
    return A, t
end
A_an, t = amplitude(an_file)
A_fc, _ = amplitude(fc_file)
nothing #hide

# While the wave is small it grows as ``e^{σ t}``. The slope of ``\ln A`` while it grows tenfold gives ``σ``.

function growth_rate(A, t)
    window = findall(A .< 10 * A[1])
    tw, lw = t[window], log.(A[window])
    t̄, l̄ = sum(tw) / length(tw), sum(lw) / length(lw)
    return sum((tw .- t̄) .* (lw .- l̄)) / sum((tw .- t̄) .^ 2), window
end
(σ_an, window), (σ_fc, _) = growth_rate(A_an, t), growth_rate(A_fc, t)

for (name, σ, σ_theory) in (("AN2D", σ_an, stability.an.σ), ("FC2D", σ_fc, stability.fc.σ))
    println("$name: σ = $(round(σ; sigdigits = 4)) s⁻¹, against $(round(σ_theory; sigdigits = 4)) s⁻¹ from its ",
            "linear stability, $(round(100 * (σ / σ_theory - 1); digits = 1)) %")
end

# The two models grow at the same rate, 3 % below that of the linear stability, for the same reason as the power
# method: solved on the profiles of the layer alone, the linear problem gives 0.338 s⁻¹ after 2 s and 0.316 s⁻¹ after
# 6 s, and the rate measured over the first 7 s lies within that range.
#
# The amplitude of the wave in both models, on a logarithmic scale, against the growth of the linear stability. The
# wave stops growing as the billows form.

fig = Figure(size = (900, 400))
ax = Axis(fig[1, 1]; xlabel = "time t (s)", ylabel = "amplitude A of w (m s⁻¹)", yscale = log10)
lines!(ax, t, A_an; label = "AN2D")
scatter!(ax, t[1:4:end], A_fc[1:4:end]; markersize = 5, color = Makie.wong_colors()[2], label = "FC2D")
t_fit = t[1:2*last(window)]
lines!(ax, t_fit, A_an[1] .* exp.(stability.an.σ .* t_fit); color = :black, linestyle = :dash, linewidth = 1,
       label = "growth at the rate of the linear stability")
Legend(fig[0, 1], ax; orientation = :horizontal, framevisible = false)

save(joinpath(dir, "kelvin_helmholtz.png"), fig)
fig
