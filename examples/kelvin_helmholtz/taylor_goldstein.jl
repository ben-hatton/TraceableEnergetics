# The linear stability of a horizontal shear layer, for the Kelvin–Helmholtz example (run.jl): the viscous, diffusive
# Taylor–Goldstein problem on the vertical grid of the models, staggered like it.

"""
    (; σ, ŵ) = taylor_goldstein(k, profiles, ν, κ, dz)

Growth rate σ [s⁻¹] and vertical velocity ŵ (on the `Mz + 1` w-faces, zero on the walls) of the fastest wave of
wavenumber k [m⁻¹] on a layer of `profiles` `(; ū, N²)`: the mean velocity ū [m s⁻¹] on the `Mz` cells of a column
and the squared buoyancy frequency N² [s⁻²] on its `Mz - 1` interior w-faces, from the bottom, `dz` [m] apart; ν and κ
[m² s⁻¹] are the kinematic viscosity and the diffusivity.
A wave w = ŵ(z) e^{ikx + σt}, b = b̂(z) e^{ikx + σt} of a Boussinesq fluid obeys, with 𝓛 = ∂_z² - k²,
    σ 𝓛ŵ = -ik ū 𝓛ŵ + ik ū'' ŵ - k² b̂ + ν 𝓛²ŵ,
    σ b̂  = -ik ū b̂ - N² ŵ + κ 𝓛b̂,
with ŵ = ∂_z²ŵ = 0 on the free-slip walls and ∂_z b̂ = 0 on the insulating walls. On the grid of the model, ŵ is on
the interior w-faces and b̂ on the cells; centred differences give ∂_z², the averages between faces and cells carry
b̂ to the faces and N² ŵ to the cells, and σ is the eigenvalue of largest real part.
"""
function taylor_goldstein(k, (; ū, N²), ν, κ, dz)
    Mz = length(ū)
    # ∂_z² on the interior faces (ŵ = 0 on the walls) and on the cells (b̂ beyond a wall equal to b̂ next to it)
    D²w = Matrix(SymTridiagonal(fill(-2.0, Mz - 1), ones(Mz - 2))) ./ dz^2
    D²b = Matrix(SymTridiagonal(fill(-2.0, Mz), ones(Mz - 1))); D²b[1, 1] = D²b[Mz, Mz] = -1.0; D²b ./= dz^2
    # averages from the cells to the interior faces, and from the faces to the cells (zero on the walls)
    to_faces = [(j == i) + (j == i + 1) for i in 1:Mz-1, j in 1:Mz] ./ 2
    to_cells = Matrix(transpose(to_faces))
    # ū'' on the cells, with ∂_z ū = 0 on the free-slip walls, then on the faces
    ū_ext = [ū[1]; ū; ū[end]]
    ū″ = (ū_ext[1:end-2] .- 2 .* ū_ext[2:end-1] .+ ū_ext[3:end]) ./ dz^2
    U_f, U″_f = Diagonal(to_faces * ū), Diagonal(to_faces * ū″)
    L, Lb = D²w - k^2 * I, D²b - k^2 * I
    A = [(-im * k * U_f * L + im * k * U″_f + ν * L^2)   (-k^2 * to_faces);
         (-to_cells * Diagonal(N²))                     (-im * k * Diagonal(ū) + κ * Lb)]
    B = [L zeros(Mz - 1, Mz); zeros(Mz, Mz - 1) I(Mz)]
    (; values, vectors) = eigen(B \ A)
    n = argmax(real.(values))
    return (σ = real(values[n]), ŵ = [0; vectors[1:Mz-1, n]; 0])
end
