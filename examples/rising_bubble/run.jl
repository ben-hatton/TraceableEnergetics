# # A rising warm bubble: diagnostics and outputs
#
# This is the fourth example. A bubble of warm water, at rest in a tank of uniform temperature, rises, spreads and
# rolls up into a pair of vortices, while it mixes with its surroundings. The phenomenon is simple; this example is
# about how to look at it: what the models can compute along a run, how to add a quantity of your own, and how to save
# fields and numbers to files, read them back, and make figures and videos from them. This example demonstrates
#
#   * the diagnostics of a model, listed with `diagnostic_info`, and the book of `diagnostics` that computes them,
#   * how to define diagnostics of your own with `entry`, a field and a number, and add them to the book,
#   * how to save diagnostics to data files, in NetCDF or JLD2 (`DataFile`), less often than the outputs (`Thinned`),
#   * how to read them back (`read_diagnostic`), and make figures from them,
#   * how to record videos of any diagnostic, your own included (`DiagnosticVideo`).
#
# Run it from the TraceableEnergetics folder with
#
# ```
# julia -t 4 --project=. examples/rising_bubble/run.jl
# ```
#
# It takes about four minutes, two of them to compile the models.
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

# ## The tank, the grid and the walls
#
# A tank 0.5 m wide and 1 m tall, with 48 × 96 square cells of about 1 cm, closed on all four sides by walls that let
# no heat or salt through and exert no stress.

space = Tank2D(Lx = 0.5, Lz = 1.0, g = 10.0)
domain = Box2D(Mx = 48, Mz = 96, Hx = 1, Hz = 1, boundary = (Bounded, Bounded))

closed = Wall(tangential = FreeSlip(), tracers = (Flux(0.0), Flux(0.0)))
boundary_conditions = BoxBoundaryConditions(domain; left = closed, right = closed, bottom = closed, top = closed)
nothing #hide

# ## The models
#
# As in the third example, the viscosity and the diffusivity are large enough for the grid to resolve the filaments
# that the bubble draws out. AN2D is built about the uniform density ρ0.

ν = κ = 2e-5                      # kinematic viscosity and diffusivity of heat and salt [m² s⁻¹]

physics = (; mgr = VectorizedCPU(), domain, space, fluid, boundary_conditions,
    spatial_scheme = Centred2(),
    vortex_scheme = VortexEnergyCons(),
    thermoflux_scheme = ThermoFluxConsistent(k_T = κ, k_q = κ),   # diffusivities of heat and salt [m² s⁻¹]
    viscosity_scheme = ViscosityScheme(dyn_visc = ρ0 * ν))        # dynamic viscosity [Pa s]

fc = FC2D(physics)
an = AN2D((; physics..., buoyancy_scheme = ThermodynamicForcing(),
          anelastic_reference = AnelasticReference(domain, space, ρ0; pref = p0), gauge_offset = 0.0))
nothing #hide

# ## The bubble
#
# A bubble ``Δθ = 5`` K warmer than the water around it, of radius ``r = 8`` cm, centred 20 cm above the bottom, with a
# smooth edge:
#
# ```math
# θ = T_0 + Δθ \cos^2\left(\frac{π}{2} \min\left(\frac{d}{r}, 1\right)\right),
# ```
#
# with ``d`` the distance from its centre. Its buoyancy ``g α_T Δθ = 10^{-2}`` m s⁻² accelerates it to a few
# centimetres per second. FC2D's density is in hydrostatic balance with the temperature, column by column.

Δθ, r, z_bubble = 5.0, 0.08, 0.2
bubble(x, z) = cos(π / 2 * min(hypot(x - space.Lx / 2, z - z_bubble) / r, 1))^2
θ(x, z) = T0 + Δθ * bubble(x, z)
q(x, z) = q0

density = CFCompressible.balanced_density(fc; consvar = θ, q, pref = p0)
an_state = CFAnelastics.initialize(an; consvar = θ, q)
fc_state = CFCompressible.initialize(fc; density, consvar = θ, q)
nothing #hide

# ## The diagnostics
#
# Each model computes many diagnostics along a run: the state, the thermodynamics, the energy budget, and more.
# `diagnostic_info` lists them, each with its long name, its units and its location on the grid: a tuple of `Cell()`
# or `Face()` along ``x`` and ``z``, or `()` for a number.

info = diagnostic_info(an)
println(length(info), " diagnostics of AN2D, among them")
for name in (:conservative_variable, :w, :vorticity, :kinetic_energy, :integrated_kinetic_energy)
    println("  ", rpad(name, 27), info[name].long_name, " [", info[name].units, "], at ", info[name].location)
end

# They are computed by a book of recipes, `diagnostics(model)`, which `loop` opens at each output. A recipe computes
# its diagnostic from others, named by its arguments, and the book computes each one only once per output, when an
# output asks for it.
#
# ## Diagnostics of your own
#
# A diagnostic of your own is an `entry`: a long name, units, a location and a recipe. Here are two, built from the
# diagnostics of the model.
#
# The speed of the water at the cells, ``|\mathbf{u}| = \sqrt{2K}``, from the kinetic energy per unit mass ``K``. A
# field on the grid needs an array of its own, with the halo, which `alloc` makes once; the recipe fills it at each
# output.
#
# The height of the centre of heat of the bubble, the mean height weighted by the excess of temperature,
#
# ```math
# z_c = \frac{\sum z \, (θ - T_0)}{\sum (θ - T_0)},
# ```
#
# a number, which needs no array.
#
# Each model needs its own entries, as the array of the speed belongs to one model.

function own_entries(model)
    speed = alloc(Float64, model.mgr, model.domain, (Cell(), Cell()))
    _, z = diagnostic_coordinates(model, :conservative_variable)
    return (; speed = entry("speed |u| = √(2K)", "m s⁻¹", (Cell(), Cell()),
                            kinetic_energy -> (speed .= sqrt.(2 .* kinetic_energy); speed)),
              centre_of_heat = entry("height of the centre of heat of the bubble", "m", (),
                                     (model, conservative_variable) -> begin
                                         excess = interior(model.domain, conservative_variable) .- T0
                                         sum(excess .* z') / sum(excess)
                                     end))
end
an_entries, fc_entries = own_entries(an), own_entries(fc)
nothing #hide

# The book of each model, with its entries:

an_book = diagnostics(an; entries = an_entries)
fc_book = diagnostics(fc; entries = fc_entries)
nothing #hide

# ## The outputs
#
# `loop` records its outputs at the start and at the end of each time slice, here every 0.25 s. Each output records
# what it wants from the book:
#
#   * a `DataFile` saves full fields, with their halo, and numbers, in NetCDF (`.nc`), for any program that reads it,
#     or JLD2 (`.jld2`), for Julia; here the temperature, the vertical velocity, the speed and the centre of heat, every
#     0.5 s in NetCDF, and every second in JLD2, as `Thinned` passes on one output in `every`;
#   * a `DiagnosticVideo` keeps a frame of a field at each output; here the temperature and the speed.
#
# The outputs need the same entries as the book, to know their names, units and locations.

dir = mkpath(joinpath(@__DIR__, "output"))
names = (:conservative_variable, :w, :speed, :centre_of_heat)
function outputs(model, label, entries)
    nc = Thinned(DataFile(joinpath(dir, "bubble_$label.nc"), model, names; entries), 2)
    jld2 = Thinned(DataFile(joinpath(dir, "bubble_$label.jld2"), model, names; entries), 4)
    videos = (θ = DiagnosticVideo(model, :conservative_variable), speed = DiagnosticVideo(model, :speed; entries))
    return Outputs(nc, jld2, videos...), videos
end
an_outputs, an_videos = outputs(an, "AN2D", an_entries)
fc_outputs, fc_videos = outputs(fc, "FC2D", fc_entries)
nothing #hide

# ## Running the models
#
# Each model runs for 40 s, with its own book.

params = (; Nslice = 160, slice_size = 0.25, dt_max = 0.05, cfl = 0.9)

CFAnelastics.loop(an_state, an, CFTimeSchemes.RungeKutta4(an), params; outputs = an_outputs, book = an_book)
CFCompressible.loop(fc_state, fc, CFTimeSchemes.RungeKutta4(fc), params; outputs = fc_outputs, book = fc_book)
nothing #hide

# ## Videos
#
# The temperature of the two models, side by side: the bubble rises, flattens, and rolls up at its edges into a pair of
# vortices, which carry the warm water up and apart.

save(joinpath(dir, "rising_bubble.mp4"), an_videos.θ, fc_videos.θ)
nothing #hide

# ![](output/rising_bubble.mp4)
#
# The speed, a diagnostic of our own: fastest in the rising core of the bubble, between its two vortices, and still at
# their centres.

save(joinpath(dir, "rising_bubble_speed.mp4"), an_videos.speed, fc_videos.speed; colormap = :viridis)
nothing #hide

# ![](output/rising_bubble_speed.mp4)
#
# ## Reading the data files
#
# `read_diagnostic` reads a diagnostic back from a data file of either format: the field at every output, with its
# halo, as an array over ``(x, z, t)``, or a number as a vector over ``t``, and the times. The two formats hold the same
# values.

θ_nc, t_nc = read_diagnostic(joinpath(dir, "bubble_AN2D.nc"), :conservative_variable)
θ_jld2, t_jld2 = read_diagnostic(joinpath(dir, "bubble_AN2D.jld2"), :conservative_variable)
println("NetCDF: $(size(θ_nc, 3)) outputs, every $(t_nc[2] - t_nc[1]) s; JLD2: $(size(θ_jld2, 3)) outputs, every ",
        "$(t_jld2[2] - t_jld2[1]) s; the same at the times of both: ", θ_nc[:, :, 1:2:end] == θ_jld2)

# Snapshots of the temperature of each model, from the NetCDF files: `interior` strips the halo, and
# `diagnostic_coordinates` gives the coordinates of the points of a diagnostic.

x, z = diagnostic_coordinates(an, :conservative_variable)
fig = Figure(size = (1000, 750))
for (row, label) in enumerate(("AN2D", "FC2D"))
    θ_file, t = read_diagnostic(joinpath(dir, "bubble_$label.nc"), :conservative_variable)
    for (column, time) in enumerate((0, 10, 20, 30, 40))
        n = findfirst(≈(time), t)
        ax = Axis(fig[row, column]; title = "$label, t = $time s", aspect = DataAspect())
        heatmap!(ax, x, z, interior(domain, θ_file[:, :, n]); colormap = :thermal, colorrange = (T0, T0 + Δθ))
        hidedecorations!(ax)
    end
end
Colorbar(fig[:, 6]; colormap = :thermal, limits = (T0, T0 + Δθ), label = "θ (K)")

save(joinpath(dir, "rising_bubble.png"), fig)
fig

# The height of the centre of heat, our own number, read from the files of both models: the bubble accelerates, then
# slows as it spreads and mixes. The two models agree.

fig = Figure(size = (700, 400))
ax = Axis(fig[1, 1]; xlabel = "time t (s)", ylabel = "height of the centre of heat (m)")
for (label, style) in (("AN2D", :solid), ("FC2D", :dash))
    z_c, t = read_diagnostic(joinpath(dir, "bubble_$label.nc"), :centre_of_heat)
    lines!(ax, t, z_c; label, linestyle = style)
end
axislegend(ax; position = :lt)

save(joinpath(dir, "rising_bubble_height.png"), fig)
fig
