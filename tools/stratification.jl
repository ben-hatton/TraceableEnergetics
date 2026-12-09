## BUOYANCY FREQUENCY, SHEAR AND GRADIENT RICHARDSON NUMBER
# Sign convention: z points up, g > 0 is the magnitude of gravity, buoyancy b = -g (ρ - ρ_ref) / ρ_ref, N² > 0 is stable.

"Gradient Richardson number above which the Miles-Howard theorem ensures linear stability of a parallel shear flow."
const RICHARDSON_CRITICAL = 1 // 4

"""
    N² = buoyancy_frequency2_from_buoyancy(dbdz)

Squared buoyancy frequency [1/s²], `N² = ∂b/∂z`, from the vertical gradient of buoyancy [1/s²]. Positive if stable.
"""
buoyancy_frequency2_from_buoyancy(dbdz) = dbdz

"""
    N² = buoyancy_frequency2_from_density(g, ρ, dρdz; c² = Inf)

Squared buoyancy frequency [1/s²], `N² = -(g/ρ) ∂ρ/∂z - g²/c²`, from the density `ρ` [kg/m³] and its vertical gradient
`dρdz` [kg/m⁴]. `c²` [m²/s²] is the squared adiabatic sound speed `(∂p/∂ρ)ₛ` of the fluid at fixed composition, for any
equation of state: the default `Inf` gives the incompressible/Boussinesq form (potential-density gradient).
For a compressible fluid, pass the in-situ density gradient and `c²`; for a potential-density gradient keep `c² = Inf`.
"""
buoyancy_frequency2_from_density(g, ρ, dρdz; c² = Inf) = -g / ρ * dρdz - g^2 / c²

"""
    N² = buoyancy_frequency2_from_coefficients(g, α, dθdz, β = 0, dSdz = 0)

Squared buoyancy frequency [1/s²], `N² = g (α ∂θ/∂z - β ∂S/∂z)`, of a binary fluid: `α` [1/K] thermal expansion and
`β` [1/(unit of S)] haline contraction coefficients of the equation of state, `θ` potential temperature [K], `S` the
second component. Gradients are of the conservative/potential variables, so no compressibility term appears.
"""
buoyancy_frequency2_from_coefficients(g, α, dθdz, β = 0, dSdz = 0) = g * (α * dθdz - β * dSdz)

"""
    N² = buoyancy_frequency2_from_volume(g, ρ_b, ∂v∂ϑ, ∂v∂q, dϑdz, dqdz)

Squared buoyancy frequency [1/s²], `N² = g ρ_b (∂v/∂ϑ ∂ϑ/∂z + ∂v/∂q ∂q/∂z)`, of a binary fluid, from the derivatives of
its specific volume `v` [m³/kg] with respect to its conservative variable `ϑ` and its composition `q` at fixed pressure,
and the vertical gradients of `ϑ` and `q`. A parcel lifted adiabatically keeps `ϑ` and `q`, and its excess of specific
volume over that of its surroundings makes its buoyancy; `ρ_b` [kg/m³] converts one into the other: `1/v` for a
compressible fluid, `ρ_R` for an anelastic fluid of buoyancy `g (ρ_R v - 1)` (`v` at the reference pressure).
"""
buoyancy_frequency2_from_volume(g, ρ_b, ∂v∂ϑ, ∂v∂q, dϑdz, dqdz) = g * ρ_b * (∂v∂ϑ * dϑdz + ∂v∂q * dqdz)

"""
    N² = buoyancy_frequency2_profile(fluid, g, p, ϑ, q, dz; ρ_b = nothing)

Squared buoyancy frequency [1/s²] on the interior faces between the cells of a column, from the pressure `p` [Pa], the
conservative variable `ϑ` and the composition `q` at the cell centres, `dz` [m] apart, from the bottom: the gradients
are the differences across each face, and the derivatives of the specific volume those of the ClimFluids `fluid` at
the means of the two cells (`buoyancy_frequency2_from_volume`). `ρ_b` [kg/m³]: a number or the values on the faces,
or `nothing` for `1/v` (a compressible fluid).
"""
function buoyancy_frequency2_profile(fluid, g, p, ϑ, q, dz; ρ_b = nothing)
    face_mean(f) = (f[1:end-1] .+ f[2:end]) ./ 2
    # (v, ∂v/∂p, ∂v/∂ϑ, ∂v/∂q) on each face
    volume = fluid(:p, :consvar, :q).volume_functions.(face_mean(p), face_mean(ϑ), face_mean(q))
    ρ = isnothing(ρ_b) ? inv.(getindex.(volume, 1)) : ρ_b
    return buoyancy_frequency2_from_volume.(g, ρ, getindex.(volume, 3), getindex.(volume, 4), diff(ϑ) ./ dz, diff(q) ./ dz)
end

"""
    p = hydrostatic_pressure(fluid, g, ϑ, q, dz; pref)

Pressure [Pa] at the centres of a column of cells of height `dz` [m], from the bottom, in hydrostatic balance
`∂p/∂z = -g / v(p, ϑ, q)` with `p = pref` at the bottom (z = 0), for the conservative variable `ϑ` and composition `q`
of each cell and the specific volume `v` of the ClimFluids `fluid`: a step of `dz/2` from the bottom to the first
centre, at the density of the first cell, then steps of `dz` between centres with the mean of the two densities
(trapezoidal rule), each implicit step solved by fixed-point iteration.
"""
function hydrostatic_pressure(fluid, g, ϑ, q, dz; pref)
    ρ(p, j) = 1 / fluid(:p, :consvar, :q).specific_volume(p, ϑ[j], q[j])
    p = fill(float(pref), length(ϑ))
    for j in eachindex(p)
        below, ρ_below, h = j == 1 ? (pref, nothing, dz / 2) : (p[j-1], ρ(p[j-1], j - 1), dz)
        for _ in 1:20      # converges by g h / c² per iteration, c the speed of sound
            p[j] = below - g * h * (isnothing(ρ_below) ? ρ(p[j], j) : (ρ_below + ρ(p[j], j)) / 2)
        end
    end
    return p
end

"Buoyancy frequency `√N²` [1/s] for `N² ≥ 0`; `NaN` for unstable `N² < 0` (use `N²` itself there)."
buoyancy_frequency(N²) = N² ≥ 0 ? sqrt(N²) : oftype(float(N²), NaN)

"Buoyancy period `2π / N` [s] for `N² > 0` (`Inf` for `N² = 0`, `NaN` if unstable)."
buoyancy_period(N²) = 2π / buoyancy_frequency(N²)

"Squared vertical shear `S² = (∂u/∂z)² + (∂v/∂z)²` [1/s²]; `dvdz` optional (2D box)."
shear2(dudz, dvdz = 0) = dudz^2 + dvdz^2

"Gradient Richardson number `Ri = N² / S²` [1]; `Ri < 1/4` is necessary for shear instability (`RICHARDSON_CRITICAL`)."
richardson_gradient(N², S²) = N² / S²

"Shear-to-stratification ratio `S² / N²` [1] (inverse gradient Richardson number)."
shear_ratio(S², N²) = S² / N²

"Ozmidov scale `√(ε / N³)` [m], largest overturning scale in stratified turbulence, from dissipation `ε` [m²/s³]."
ozmidov_scale(ε, N²) = sqrt(ε / N²^(3 // 2))

"Buoyancy scale `U / N` [m]: vertical displacement at which kinetic energy is exhausted against stratification."
buoyancy_scale(U, N²) = U / sqrt(N²)

"""
    dfdz = vertical_gradient(f, dz)

Centred difference `(f[:, k+1] - f[:, k-1]) / 2dz` along the second dimension of a 2D array, one-sided at the first and
last rows. For an interior array on a uniform grid (no halo): the caller supplies fields at the points wanted.
"""
function vertical_gradient(f::AbstractMatrix, dz)
    g = similar(f, float(eltype(f)))
    n = size(f, 2)
    @views begin
        g[:, 2:n-1] .= (f[:, 3:n] .- f[:, 1:n-2]) ./ 2dz
        g[:, 1] .= (f[:, 2] .- f[:, 1]) ./ dz
        g[:, n] .= (f[:, n] .- f[:, n-1]) ./ dz
    end
    return g
end
