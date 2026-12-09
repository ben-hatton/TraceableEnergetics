# The pieces shared by the initial conditions of both models: the conservative variable of a potential temperature,
# the velocity of a mean flow, and a reproducible random streamfunction

@testset "setups" begin
    # consvar from θ by ClimFluids, for consvar = θ and consvar = entropy; independent of pressure (entropic)
    params = (; p0 = 1e5, T0 = 280.0, q0 = 0.035, Cp0 = 4000.0, v0 = 1e-3, α_T = 2e-4, α_q = 0.8, α_p = 1e-6,
              M_s = 3.14038218e-2, R = 8.31446261815324, α_TT = 1e-5, γ = 1e-7)
    fluid_θ, fluid_s = NonlinearBinaryFluid(:potential_temperature, params), NonlinearBinaryFluid(:entropy, params)
    @test consvar_from_theta(fluid_θ, 290.0, 0.03)(0.0, 0.0) == 290.0
    @test consvar_from_theta(fluid_s, 290.0, 0.03)(0.0, 0.0) ≈ fluid_s(:p, :theta, :q).conservative_variable(2e7, 290.0, 0.03)
    # the parts of a model that these use: periodic in x, walls in z, 8 × 4 cells of 0.25 m with one halo cell (10 × 6
    # cells, 10 × 6 u-faces, 10 × 7 w-faces)
    model = (; fluid = fluid_θ, domain = Box2D(Mx = 8, Mz = 4, Hx = 1, Hz = 1, boundary = (Periodic, Bounded)),
             space = Tank2D(Lx = 2.0, Lz = 1.0, g = 9.81), dz = 0.25)
    # a mean flow u(z) on the u-faces at the heights of the cell centres (z = 0.125 in the first interior row), none on
    # the w-faces
    u, w = mean_flow(model, z -> 2z)
    @test size(u) == (10, 6) && size(w) == (10, 7) && u[3, 2] ≈ 0.25 && u[3, 5] ≈ 1.75 && all(iszero, w)
    # the noise vanishes on the walls, is periodic in the periodic direction, and is the same at every call
    ψ = noise(model; amplitude = 1.0)
    @test ψ(0.7, 0.0) == 0 && abs(ψ(0.7, 1.0)) < 1e-15
    @test ψ(0.0, 0.4) ≈ ψ(2.0, 0.4)
    @test ψ(0.3, 0.4) == noise(model; amplitude = 1.0)(0.3, 0.4) != noise(model; amplitude = 1.0, seed = 2)(0.3, 0.4)
end
