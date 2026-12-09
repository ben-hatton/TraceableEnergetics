# Canonical setups on a model. Included in a model test module (AnelasticTests, CompressibleTests), which includes
# config.jl (fluid, Lz, T0, q0, ρ0, U), helpers.jl (evaluate, all_finite, interior_Xz, interior_xZ) and the model file.
using TraceableEnergetics: TraceableEnergetics, noise

# round-off level of the momentum tendency: B = h - πθ - μq is a difference of O(Cp θ) numbers, divided by Δx
momentum_roundoff(model) = 100 * eps() * fluid.Cp0 * T0 / min(model.dx, model.dz)

# The fields of each canonical setup (consvar, q, u, ψ): the fluid of config.jl carries the potential temperature, so
# consvar = θ; u(z) is the mean flow [m s⁻¹] and ψ(X, Z) the mass streamfunction of the perturbation [kg m⁻¹ s⁻¹].
no_flow, no_perturbation = z -> 0.0, (X, Z) -> 0.0
# at rest, stratified: θ and q linear in z
rest = (; consvar = (x, z) -> T0 + z / Lz, q = (x, z) -> q0 - 0.002 * z / Lz, u = no_flow, ψ = no_perturbation)
# Kelvin-Helmholtz: a tanh shear layer U/2 tanh((z - Lz/2)/δ) over a tanh step of θ of the same thickness δ, kicked by
# one wavelength of ψ across the box, centred on the layer, and zero on the walls (periodic x)
kelvin_helmholtz = let δ = Lz / 20
    (; consvar = (x, z) -> T0 + 0.5 * tanh((z - Lz / 2) / δ), q = (x, z) -> q0, u = z -> U / 2 * tanh((z - Lz / 2) / δ),
       ψ = (X, Z) -> 0.01 * ρ0 * U * δ * sin(π * Z / Lz) * cos(2π * X / Lx) * exp(-((Z - Lz / 2) / 2δ)^2))
end
# Rayleigh-Bénard: conduction from a warm bottom to a cool top, triggered by noise
rayleigh_benard(model) = (; consvar = (x, z) -> T0 + 1 - z / Lz, q = (x, z) -> q0, u = no_flow,
                            ψ = noise(model; amplitude = 1e-3 * ρ0 * Lz))
# rising bubble: 0.5 K warmer, of radius Lz/5 at (Lx/2, Lz/4), with a smooth cosine edge, in a neutral fluid
rising_bubble = let r = Lz / 5, xc = Lx / 2, zc = Lz / 4
    (; consvar = (x, z) -> T0 + 0.5 * cos(π / 2 * min(hypot(x - xc, z - zc) / r, 1))^2, q = (x, z) -> q0,
       u = no_flow, ψ = no_perturbation)
end
# lock exchange: water 0.5 K warmer on the right, across a tanh front of width Lx/50 at x = Lx/2
lock_exchange = (; consvar = (x, z) -> T0 + 0.5 * (1 + tanh((x - Lx / 2) / (Lx / 50))) / 2, q = (x, z) -> q0,
                   u = no_flow, ψ = no_perturbation)

# canonical setups, on the periodic and the closed-box configurations
setups(box) = (
    ("rest", rest, box.periodic),
    ("Kelvin-Helmholtz", kelvin_helmholtz, box.periodic),
    ("Rayleigh-Bénard", rayleigh_benard(box.periodic), box.periodic),
    ("rising bubble", rising_bubble, box.closed),
    ("lock exchange", lock_exchange, box.closed))

# every setup gives a finite state with finite tendencies; the rest state stays at rest
function test_canonical(init, tend!, periodic, closed)
    for (name, fields, m) in setups((; periodic, closed))
        s = init(m, fields)
        ds, _ = evaluate(tend!, m, s)
        @test all_finite(s) && all_finite(ds)
        if name == "rest"
            @test maximum(abs, ds.u[interior_Xz(m.domain)...]) < momentum_roundoff(m)
            @test maximum(abs, ds.w[interior_xZ(m.domain)...]) < momentum_roundoff(m)
        end
    end
end
