## OUTPUT OF THE DIAGNOSTICS DURING A RUN
#
# `loop` calls its `outputs` at t = 0 and at the end of each time slice, and closes them when the run ends. `Outputs`
# opens the diagnostics session once per call and hands it to each output: a `DataFile` (NetCDF or JLD2) writes the
# full arrays, with halo, for post-processing, and is closed at the end; a `DiagnosticVideo` keeps the interior, for
# viewing, and is saved at the end; an `IntegralSeries` keeps the integrals over the box at every call, and `Thinned`
# passes on only every n-th call. Any other output only needs `record!(output, session, t)` and `close(output)`.

"""
    outputs = Outputs(output...)

Outputs of a run, the `outputs` of `loop`: called as `outputs(model, state, dstate, scratch, book, t)` at time `t`
[s], it records the diagnostics of the state in each output with `record!`, and `close(outputs)`, called by `loop`
when the run ends, closes the data files and saves the videos. `outputs[k]` is the k-th output.

# Example
```julia
outputs = Outputs(DataFile("run.nc", model, (:u, :w)), DataFile("run.jld2", model, (:u, :w)),
                  DiagnosticVideo(model, :potential_temperature; file = "run.mp4"))
CFAnelastics.loop(state, model, scheme, params; outputs)     # writes run.nc, run.jld2 and run.mp4
```
"""
struct Outputs{O <: Tuple}
    outputs::O
end
Outputs(outputs...) = Outputs(outputs)

function (outputs::Outputs)(model, state, dstate, scratch, book, t)
    session = open(book; state, dstate, scratch, model)
    foreach(output -> record!(output, session, t), outputs.outputs)
    close(session)
    return outputs
end
Base.getindex(outputs::Outputs, k) = outputs.outputs[k]
Base.close(outputs::Outputs) = foreach(close, outputs.outputs)

"""
    output = record!(output, session, t)

Record the diagnostics of the open diagnostics `session` at time `t` [s] in `output` (a `DataFile`, a
`DiagnosticVideo`, or any output of `Outputs`).
"""
function record! end

#####
##### Data files
#####

"""
    file = DataFile(path, model, names; reference_state = nothing, entries = (;))
    field, t = read_diagnostic(path, name)

File of the diagnostics `names` (a tuple of symbols, see `diagnostic_info(model)`) of `model`, as full arrays with
halo, one per time slice, for post-processing; the format is chosen from the extension of `path`:
- `.nc`: NetCDF, a variable per diagnostic on the dimensions of its grid location and time, e.g. `(X, z, t)` for
  `(Face(), Cell())`, with its `long_name`, `units` and `location` ("Xz"), the coordinates (x, X, z, Z) [m] of every
  point, halo included, the times `t` [s], and the grid (Mx, Mz, Hx, Hz, Lx, Lz, dx, dz) as global attributes;
- `.jld2`: JLD2, the same contents, with the diagnostic at slice n under `"name/n"` and its time under `"t/n"`.
A number (location `()`, e.g. `integrated_kinetic_energy`) is a variable on `t` alone, with the location "none" in
NetCDF. A profile on the z axis (location `(nothing, Cell())`, e.g. `p_star`) is a variable on (z, t). The diagnostics
of a reference state need it as the keyword `reference_state`, and the user's own diagnostics their `entries`, as for
`diagnostics`. An existing file is overwritten.
`loop` closes it when the run ends (otherwise, `close(file)`).

`read_diagnostic` reads back the diagnostic `name` from either format: an (x, z, t) array, with halo, for a field, a
vector over t for a number, and the times [s].
"""
mutable struct DataFile{Handle, Names}
    const handle::Handle        # NCDataset or JLD2 file
    const names::Names          # tuple of the recorded diagnostics
    slices::Int                 # number of slices recorded so far
end

function DataFile(path::AbstractString, model, names::Tuple; reference_state = nothing, entries = (;))
    mkpath(dirname(abspath(path)))
    info = NamedTuple{names}(diagnostic_info(model; reference_state, entries))
    handle = create_file(Val(Symbol(extension(path))), path, model, info)
    return DataFile(handle, names, 0)
end

Base.close(file::DataFile) = close(file.handle)

read_diagnostic(path::AbstractString, name) = read_diagnostic(Val(Symbol(extension(path))), path, name)

extension(path) = lstrip(splitext(path)[2], '.')
create_file(::Val{E}, path, model, info) where E = throw(ArgumentError("unknown data file format .$E, use .nc or .jld2"))
read_diagnostic(::Val{E}, path, name) where E = throw(ArgumentError("unknown data file format .$E, use .nc or .jld2"))

"""
    grid = grid(model)

The grid of `model`: the numbers of cells (Mx, Mz) and of halo cells (Hx, Hz), the size of the box (Lx, Lz) [m] and
the cell sizes (dx, dz) [m].
"""
grid((; domain, space, dx, dz)) = let (Mx, Mz) = dims(domain), (Hx, Hz) = halo_size(domain)
    (; Mx, Mz, Hx, Hz, space.Lx, space.Lz, dx, dz)
end
"""
    coordinates = grid_coordinates(model)

The coordinates [m] of each grid location of `model`, halo included: x and z of the cell centres, X and Z of the faces.
"""
grid_coordinates((; domain, dx, dz)) =
    (; x = cellgrid(domain, dx, 1), X = facegrid(domain, dx, 1), z = cellgrid(domain, dz, 2), Z = facegrid(domain, dz, 2))

## NetCDF

function create_file(::Val{:nc}, path, model, info)
    ds = NCDataset(path, "c")
    ds.attrib["model"] = string(nameof(typeof(model)))
    foreach(((key, value),) -> ds.attrib[string(key)] = value, pairs(grid(model)))
    # a dimension per grid letter, halo included, with its coordinates, and the time, of unlimited length
    for (dim, coordinate) in pairs(grid_coordinates(model))
        defVar(ds, string(dim), coordinate, (string(dim),); attrib = ["units" => "m"])
    end
    defDim(ds, "t", Inf)
    defVar(ds, "t", typeof(model.dx), ("t",); attrib = ["units" => "s"])
    # a variable per diagnostic, on the dimensions of its grid location, e.g. (Face(), Cell()) ↦ ("X", "z", "t"),
    # (nothing, Cell()) ↦ ("z", "t"), and a number, of location (), on ("t",) alone, with the location "none"
    for (name, (; long_name, units, location)) in pairs(info)
        dims = Tuple(dimname(where, d) for (d, where) in enumerate(location) if !isnothing(where))
        defVar(ds, string(name), typeof(model.dx), (dims..., "t");
               attrib = ["long_name" => long_name, "units" => units, "location" => isempty(dims) ? "none" : join(dims)])
    end
    return ds
end

"""
    name = dimname(location, d)

The NetCDF dimension name along dimension d (1 = x, 2 = z) of a grid location: lower case for cells, upper case for
faces.
"""
dimname(::Cell, d) = ("x", "z")[d]
dimname(::Face, d) = ("X", "Z")[d]

function record!(file::DataFile{<:NCDataset}, session, t)
    n = file.slices += 1
    ds = file.handle
    ds["t"][n] = t
    for name in file.names
        value = CookBooks.get(session, name)
        # slice n of the variable: [:, :, n] for a field, [n] for a number (ndims of a number is 0)
        ds[string(name)][ntuple(_ -> Colon(), ndims(value))..., n] = value
    end
    return file
end

read_diagnostic(::Val{:nc}, path, name) =
    NCDataset(ds -> (Array(ds[string(name)].var), Array(ds["t"].var)), path)

## JLD2

function create_file(::Val{:jld2}, path, model, info)
    file = jldopen(path, "w")
    file["model"] = string(nameof(typeof(model)))
    file["grid"] = grid(model)
    file["coordinates"] = grid_coordinates(model)
    file["info"] = info
    return file
end

function record!(file::DataFile{<:JLD2.JLDFile}, session, t)
    n = file.slices += 1
    file.handle["t/$n"] = t
    for name in file.names
        file.handle["$name/$n"] = CookBooks.get(session, name)
    end
    return file
end

read_diagnostic(::Val{:jld2}, path, name) = jldopen(path, "r") do file
    slices = 1:length(keys(file["t"]))
    return stack(n -> file["$name/$n"], slices), [file["t/$n"] for n in slices]
end

#####
##### Time series of the integrals over the box, and outputs at a coarser interval
#####

"""
    series = IntegralSeries(model, names; reference_state = nothing, entries = (;), file = nothing)
    series = read_series(file)

An output of `Outputs` (see `record!`) that keeps, at every call, the integral over the box ∫ f dx dz of each cell
diagnostic f among `names` [W m⁻¹ for a term of a budget], and the value of each number (location `()`), for time series
finer than the fields written to a data file: `series.times` [s] and `series.values[name]`. Profiles and fields on the
faces among `names` are skipped. The diagnostics of a reference state need it as the keyword `reference_state`, and
the user's own diagnostics their `entries`, as for `diagnostics`. With a
`file`, `close(series)`, called by `loop` when the run ends, saves the times and values there, in the format of its
extension:
- `.nc`: NetCDF, a variable per name on the dimension `t`, with its `long_name` and `units`: for a cell diagnostic,
  "integral over the box of" its long name, in its units times m² (e.g. J m⁻³ ↦ J m⁻¹, per unit length along y);
- `.jld2`: JLD2, the times under `"times"` and the dictionary of values under `"values"`.
`read_series` reads either back as `(; times, values)`, with `values` a dictionary from names to vectors.

# Example
```julia
series = IntegralSeries(model, (:ρq, :ρK, :ρP); file = "series.nc")   # ∫ρq [kg m⁻¹], ∫ρK and ∫ρP [J m⁻¹]
CFAnelastics.loop(state, model, scheme, params; outputs = Outputs(series), book = diagnostics(model))
(; times, values) = read_series("series.nc")
energy = values[:ρK] .+ values[:ρP]                                     # ∫ρ(K + P) dV at each output [J m⁻¹]
```
"""
struct IntegralSeries{M, F}
    model::M
    cells::Vector{Symbol}               # the cell diagnostics, integrated over the box
    numbers::Vector{Symbol}             # the numbers, kept as they are
    times::Vector{F}
    values::Dict{Symbol, Vector{F}}
    attributes::Dict{Symbol, @NamedTuple{long_name::String, units::String}}   # of each series, for NetCDF
    file::Union{Nothing, String}        # where `close` saves the series, if anywhere
end
function IntegralSeries(model, names; reference_state = nothing, entries = (;), file = nothing)
    # the format of the file, checked now rather than at the end of the run
    isnothing(file) || extension(file) in ("nc", "jld2") ||
        throw(ArgumentError("unknown file format .$(extension(file)) for an IntegralSeries, use .nc or .jld2"))
    info = diagnostic_info(model; reference_state, entries)
    cells = [name for name in names if info[name].location == (Cell(), Cell())]
    numbers = [name for name in names if info[name].location == ()]
    F = typeof(model.dx)
    # the integral of a cell diagnostic is named and measured as such; a number keeps its own name and units
    attributes = Dict(name => (; long_name = "integral over the box of " * info[name].long_name,
                                 units = integrated_units(info[name].units)) for name in cells)
    merge!(attributes, Dict(name => (; long_name = info[name].long_name, units = info[name].units) for name in numbers))
    return IntegralSeries(model, cells, numbers, F[], Dict(name => F[] for name in (cells..., numbers...)), attributes,
                          file)
end

"""
    units = integrated_units(units)

The units of the integral ∫ f dx dz of a cell diagnostic f of `units`, per unit length along y: a density per m³
becomes one per m (e.g. "W m⁻³" ↦ "W m⁻¹"), any other unit is multiplied by m² ("K" ↦ "K m²", "1" ↦ "m²").
"""
integrated_units(units) = endswith(units, "m⁻³") ? chop(units; tail = 1) * "¹" : units == "1" ? "m²" : units * " m²"

function record!(series::IntegralSeries, session, t)
    (; domain, dx, dz) = series.model
    push!(series.times, t)
    foreach(name -> push!(series.values[name], sum(interior(domain, CookBooks.get(session, name))) * dx * dz), series.cells)
    foreach(name -> push!(series.values[name], CookBooks.get(session, name)), series.numbers)
    return series
end
function Base.close(series::IntegralSeries)
    isnothing(series.file) || save_series(Val(Symbol(extension(series.file))), series.file, series)
    return series
end
read_series(file) = read_series(Val(Symbol(extension(file))), file)
read_series(::Val{E}, file) where E = throw(ArgumentError("unknown file format .$E for a series, use .nc or .jld2"))

# NetCDF: the times on the dimension t, and a variable per series on it
function save_series(::Val{:nc}, path, series)
    mkpath(dirname(abspath(path)))
    NCDataset(path, "c") do ds
        ds.attrib["model"] = string(nameof(typeof(series.model)))
        defDim(ds, "t", length(series.times))
        defVar(ds, "t", series.times, ("t",); attrib = ["units" => "s"])
        for (name, values) in series.values
            (; long_name, units) = series.attributes[name]
            defVar(ds, string(name), values, ("t",); attrib = ["long_name" => long_name, "units" => units])
        end
    end
end
read_series(::Val{:nc}, path) = NCDataset(path) do ds
    names = filter(!=("t"), keys(ds))         # every variable but the times
    return (; times = Array(ds["t"].var), values = Dict(Symbol(name) => Array(ds[name].var) for name in names))
end

# JLD2: the times and the dictionary of values
function save_series(::Val{:jld2}, path, series)
    mkpath(dirname(abspath(path)))
    JLD2.jldsave(path; times = series.times, values = series.values)
end
read_series(::Val{:jld2}, path) = JLD2.jldopen(handle -> (; times = handle["times"], values = handle["values"]), path, "r")

"""
    output = Thinned(output, every)

An output of `Outputs` that passes on to `output` only every `every`-th call, from the first: a data file of fields at a
coarser interval than the time series of an `IntegralSeries`.
"""
mutable struct Thinned{O}
    const output::O
    const every::Int
    calls::Int
end
Thinned(output, every) = Thinned(output, every, 0)
function record!(thinned::Thinned, session, t)
    (thinned.calls += 1) % thinned.every == 1 % thinned.every && record!(thinned.output, session, t)
    return thinned
end
Base.close(thinned::Thinned) = close(thinned.output)

#####
##### Videos
#####

"""
    video = DiagnosticVideo(model, name; file = nothing, label = "AN2D" or "FC2D", reference_state = nothing,
                            entries = (;), style...)
    save(file, videos...; colormap = :thermal, colorrange, framerate = 20)

Frames of the diagnostic `name` of `model` on the interior of the box, for viewing: one frame per `record!`, e.g. as
an output of `Outputs`. With a `file`, `close(video)` (called by `loop` when the run ends) saves it there, with the
keywords `style` of `save`. `save` saves one or more videos of the same diagnostic, e.g. of two models, as heatmaps
side by side, with a shared colorbar of its long name and units; the colour range defaults to that of all frames. The
diagnostics of a reference state need it as the keyword `reference_state`, and the user's own diagnostics their
`entries`, as for `diagnostics`.
"""
struct DiagnosticVideo{F, Coordinates, Style}
    file::Union{Nothing, String}    # where `close` saves the video, if anywhere
    style::Style                    # keywords of `save`
    name::Symbol
    label::String
    long_name::String
    units::String
    coordinates::Coordinates    # (x, z) of the interior points of the diagnostic [m]
    frames::Vector{Matrix{F}}   # the diagnostic on the interior, one matrix per frame
    times::Vector{F}            # time of each frame [s]
end

function DiagnosticVideo(model, name::Symbol; file = nothing, label = string(nameof(typeof(model))),
                         reference_state = nothing, entries = (;), style...)
    (; long_name, units) = diagnostic_info(model; reference_state, entries)[name]
    F = typeof(model.dx)
    return DiagnosticVideo(file, NamedTuple(style), name, label, long_name, units,
                           diagnostic_coordinates(model, name; reference_state, entries), Matrix{F}[], F[])
end

function record!(video::DiagnosticVideo, session, t)
    push!(video.frames, copy(interior_diagnostic(session, video.name)))
    push!(video.times, t)
    return video
end

function Base.close(video::DiagnosticVideo)
    isnothing(video.file) || Makie.save(video.file, video; video.style...)
    return video
end

function Makie.save(file::AbstractString, videos::DiagnosticVideo...; colormap = :thermal, colorrange = nothing,
                    framerate = 20)
    mkpath(dirname(abspath(file)))
    (; name, long_name, units) = first(videos)
    all(v -> v.name == name, videos) || throw(ArgumentError("the videos must show the same diagnostic"))
    nframes = minimum(v -> length(v.frames), videos)
    # colour range of all frames of all videos, by default
    colorrange = something(colorrange, (minimum(v -> minimum(minimum, v.frames), videos),
                                        maximum(v -> maximum(maximum, v.frames), videos)))
    frame = Observable(1)
    # panels 450 px wide, with the aspect ratio of the box, and a colorbar of the same height
    x, z = first(videos).coordinates
    width, height = 450, round(Int, 450 * (z[end] - z[1]) / (x[end] - x[1]))
    figure = Figure()
    for (k, video) in enumerate(videos)
        x, z = video.coordinates
        ax = Axis(figure[1, k]; title = lift(n -> "$(video.label)   t = $(round(video.times[n], digits = 2)) s", frame),
                  xlabel = "x [m]", ylabel = "z [m]", width, height)
        heatmap!(ax, x, z, lift(n -> video.frames[n], frame); colormap, colorrange)
    end
    Colorbar(figure[1, length(videos) + 1]; colormap, limits = colorrange, label = "$long_name [$units]", height)
    Makie.resize_to_layout!(figure)
    record(figure, file, 1:nframes; framerate) do n
        frame[] = n
    end
    return file
end
