# Initial conditions on a 2D box. A script writes its initial fields itself, as functions of the position, with z the
# height above the bottom (as in the models) and x = 0 at the left: the tracers consvar(x, z) and q(x, z), a mean flow
# u(z) [m s⁻¹] and the mass streamfunction ψ(X, Z) of a perturbation [kg m⁻¹ s⁻¹]. Each model's constructor builds its
# state from them: `CFAnelastics.initialize(model; consvar, q, velocity)` and, after the balanced density of each
# column (`CFCompressible.balanced_density`), `CFCompressible.initialize(model; density, consvar, q, velocity)`, with the
# velocity the mean flow (`mean_flow`) plus the perturbation (`perturbation_velocity`). This file holds what both
# models must share exactly and a script cannot write in a line: the conservative variable of a potential
# temperature, the velocity of a mean flow and of a perturbation, and a reproducible random streamfunction.

# The conservative variable

"""
    consvar = consvar_from_theta(fluid, θ, q)

The conservative variable consvar(x, z) of `fluid` for a potential temperature θ and composition q (numbers or
functions f(x, z)), converted by ClimFluids. consvar is an entropic variable, a function of the entropy and the
composition only, so the conversion does not depend on pressure; it is evaluated at the reference pressure p0 of θ.
(A temperature profile cannot define consvar, as T also depends on pressure.)
"""
consvar_from_theta(fluid, θ, q) =
    (x, z) -> fluid(:p, :theta, :q).conservative_variable(fluid.p0, value(θ, x, z), value(q, x, z))
value(f::Number, x, z) = f
value(f, x, z) = f(x, z)

# The initial velocity: a mean flow plus a perturbation

"""
    (u, w) = perturbation_velocity(model::AN2D, ψ)
    (u, w) = perturbation_velocity(model::FC2D, ψ; density)

Face arrays (u, w) [m s⁻¹] of a perturbation, from its mass streamfunction ψ(X, Z) [kg m⁻¹ s⁻¹]: a mass flux
discretely divergence free in every cell, ρ_R u for AN2D with its reference density
(`CFAnelastics.divergence_free_velocity`), ρ u for FC2D with the `density` of its state, e.g. from
`CFCompressible.balanced_density` (`CFCompressible.divergence_free_velocity`). The initial velocity is a mean flow plus
this perturbation, `mean_flow(model, u) .+ perturbation_velocity(model, ψ)`, for the `velocity` keyword of the models'
`initialize`.

# Example
```julia
θ(x, z) = 280.0 + 0.05 * tanh((z - 0.25) / 0.025)       # potential temperature [K], the consvar of the fluid
q(x, z) = 0.035                                          # composition [kg/kg]
u(z) = 0.05 * tanh((z - 0.25) / 0.025)                  # mean shear [m s⁻¹]
ψ(X, Z) = 0.01 * sin(π * Z / 0.5) * cos(2π * X)          # perturbation, zero at the walls z = 0, 0.5 [kg m⁻¹ s⁻¹]
an_state = CFAnelastics.initialize(an; consvar = θ, q, velocity = mean_flow(an, u) .+ perturbation_velocity(an, ψ))
density = CFCompressible.balanced_density(fc; consvar = θ, q, pref = 1e5)
fc_state = CFCompressible.initialize(fc; density, consvar = θ, q,
                                     velocity = mean_flow(fc, u) .+ perturbation_velocity(fc, ψ; density))
```
"""
perturbation_velocity(model::AN2D, ψ) = CFAnelastics.divergence_free_velocity(model, ψ)
perturbation_velocity(model::FC2D, ψ; density) = CFCompressible.divergence_free_velocity(model, density, ψ)

"""
    (u, w) = mean_flow(model, u)

Face arrays (u, w) [m s⁻¹] of a mean flow u(z), a function of the height z [m] above the bottom: u(z) on the u-faces,
at the height of their cell centres, and zero on the w-faces, halo faces included. It is uniform in x and horizontal,
so its divergence vanishes, whatever the density.
"""
function mean_flow((; domain, dz), u)
    # u(z_j) on every u-face (I, j), z_j the height of the centres of row j
    ū = [u(cellpoint(domain, dz, 2, j)) for I in 1:nfaces(domain, 1), j in 1:ncells(domain, 2)]
    # no vertical mean flow
    return ū, zeros(typeof(dz), ncells(domain, 1), nfaces(domain, 2))
end

# A random streamfunction

"""
    ψ = noise(model; amplitude, seed = 1)

Random mass streamfunction ψ(X, Z), uniform in ±amplitude [kg m⁻¹ s⁻¹] and reproducible from `seed` (a hash of the
position, wrapped in periodic directions so that the noise is periodic), multiplied by a factor vanishing on the
walls of the model's box.
"""
function noise((; domain, space); amplitude, seed = 1)
    L, B = (space.Lx, space.Lz), boundary_topology(domain)
    return (X, Z) -> wall_factor(B, X, Z, L) * amplitude *
                     (2 * (hash((position(B[1], X, L[1]), position(B[2], Z, L[2]), seed)) / typemax(UInt)) - 1)
end
position(::Periodic, x, L) = round(Int, mod(x / L, 1) * 2^30) % 2^30
position(::Bounded, x, L) = round(Int, x / L * 2^30)

wall_factor((Bx, Bz), X, Z, (Lx, Lz)) = wall_factor(Bx, X, Lx) * wall_factor(Bz, Z, Lz)
wall_factor(::Periodic, x, L) = one(x)
wall_factor(::Bounded, x, L) = sin(π * x / L)
