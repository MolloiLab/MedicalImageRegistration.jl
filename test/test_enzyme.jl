# Gradients by Enzyme: every operation against finite differences on the CPU (Float64), and the GPU, where there is one, against the CPU.
using MedicalImageRegistration, Enzyme, LinearAlgebra, Random, Test
const MR = MedicalImageRegistration
if !@isdefined(DEVICES)
    const DEVICES = Any[Array]
    if Base.find_package("CUDA") !== nothing
        @eval using CUDA
        @eval CUDA.functional() && push!(DEVICES, CuArray)
    end
end
println("devices: ", DEVICES)

both_ways = Enzyme.set_runtime_activity(Enzyme.Reverse)
"The gradient of sum(w .* f(x...)) with respect to every x."
function slopes(f, w, x...)
    function total(w, x...)
        y = f(x...)
        p = MR._new(y)
        MR._each(i -> (@inbounds p[i] = y[i] * w[i]; nothing), length(y), y)
        return MR._total(p)
    end
    d = map(zero, x)
    Enzyme.autodiff(
        both_ways,
        Enzyme.Const(total),
        Enzyme.Active,
        Enzyme.Const(w),
        map(Enzyme.Duplicated, copy.(x), d)...,
    )
    return d
end
only_ = get(ENV, "ONLY", "")
function check(name, f, x...; h = 1.0e-6, rtol = 1.0e-5, on_gpu = true)
    occursin(only_, name) || return nothing
    @testset "$name" begin
        rng = Xoshiro(7)
        y = f(x...)
        w = randn(rng, size(y)...)
        d = slopes(f, w, x...)
        for (i, xi) in enumerate(x)
            u = randn(rng, size(xi)...)
            moved(s) = sum(w .* f(ntuple(j -> j == i ? xi .+ s .* u : x[j], length(x))...))
            @test dot(d[i], u) ≈ (moved(h) - moved(-h)) / 2h rtol = rtol atol = 1.0e-9
        end
        for D in DEVICES
            (D === Array || !on_gpu) && continue
            g = slopes(f, D(Float32.(w)), map(a -> D(Float32.(a)), x)...)
            for (a, b) in zip(g, d)
                @test Array(a) ≈ b rtol = 1.0e-3 atol = 1.0e-6
            end
        end
    end
end

@testset "Enzyme" begin
    rng = Xoshiro(3)
    n = (13, 12, 11)
    soft(a, s = 1.5) = gauss_smoothing(a, eltype(a)(s))
    a, b = (5 .* soft(randn(rng, n..., 1, 1)) for _ in 1:2)
    a2, b2 = (rand(rng, 9, 8, 2, 1) for _ in 1:2)
    theta = reshape(
        [0.9 0.03 0.01 0.02; -0.02 0.93 0.02 0.01; 0.01 -0.03 0.91 -0.02],
        3,
        4,
        1,
    )
    theta2 = reshape(
        [0.893 0.0317 0.0213; -0.0229 0.927 0.0137],
        2,
        3,
        1,
    ) # no point on a pixel centre: there the slope jumps
    v = 0.4 .* soft(randn(rng, n..., 3, 1), 2.0)
    grid = affine_grid(theta, n) .+ 0.002 .* randn(rng, 3, n..., 1)
    grid2 = affine_grid(theta2, (9, 8))

    @testset "operations" begin
        check("mean square", mse_loss, a, b)
        check("Dice score", dice_score, a2, b2)
        check("Dice loss", dice_loss, abs.(a), abs.(b))
        check("local correlation", ncc_loss, a, b; rtol = 1.0e-4)
        check("mutual information", mi_loss, a, b; h = 1.0e-7, rtol = 1.0e-3)
        check("normalized mutual information", nmi_loss, a, b; h = 1.0e-7, rtol = 1.0e-3)
        check(
            "mutual information, fixed range",
            (x, y) -> mi_loss(x, y; intensity_range = (-9, 9)),
            a,
            b;
            h = 1.0e-7,
            rtol = 1.0e-3,
        )
        check(
            "sampling",
            (x, g) -> grid_sample(x, g; padding_mode = :border),
            a,
            grid;
            h = 1.0e-7,
        )
        check("sampling, zeros outside", grid_sample, a, 1.05 .* grid; h = 1.0e-7)
        check("sampling in 2D", grid_sample, a2, grid2; h = 1.0e-7)
        check("affine grid", t -> affine_grid(t, n), theta)
        check("affine grid in 2D", t -> affine_grid(t, (9, 8)), theta2)
        check("affine grid in mm", t -> affine_grid_physical(t, n, (1.0, 1.0, 3.0)), theta)
        check(
            "affine parameters",
            compose_affine,
            randn(rng, 3, 2),
            randn(rng, 3, 3, 2),
            1 .+ rand(rng, 3, 2),
            rand(rng, 3, 2),
        )
        check("elasticity", linear_elasticity, v)
        check("smoothing", x -> gauss_smoothing(x, eltype(x)(1.3)), v)
        check("warp", (x, u) -> spatial_transform(x, u ./ 10), a, v; h = 1.0e-7)
        check(
            "scaling and squaring",
            u -> diffeomorphic_transform(u ./ 10),
            v;
            h = 1.0e-7,
            rtol = 1.0e-4,
        )
        check(
            "composition",
            (p, q) -> composition_transform(p ./ 10, q ./ 10),
            v,
            reverse(v; dims = 1);
            h = 1.0e-7,
        )
        check("finer displacement", u -> resample_displacement(u, (17, 15, 14)), v)
        check(
            "inverse displacement",
            u -> invert_displacement(u ./ 20; iterations = 4),
            v;
            h = 1.0e-7,
            rtol = 1.0e-4,
        )
    end

    # the ways back written by hand (faster on the CPU) against what Enzyme makes of the plain code behind them, where no rule stands
    @testset "by hand and by Enzyme alone" begin
        bilinear, zeros_, border, yes = MR.BilinearInterpolation(),
            MR.ZerosPadding(),
            MR.BorderPadding(),
            Val(true)
        for (name, f, plain, x) in (
                ("mean square", mse_loss, MR._mse_loss_impl, (a, b)),
                ("Dice score", dice_score, MR._dice_score_impl, (a2, b2)),
                (
                    "local correlation",
                    ncc_loss,
                    (p, q) -> MR._ncc_loss_3d(p, q, 7, 1.0e-5, 1.0e-5),
                    (a, b),
                ),
                (
                    "mutual information",
                    (p, q) -> mi_loss(p, q; intensity_range = (-9, 9)),
                    (p, q) -> MR._mi_loss_impl(p, q, 64, 1.0, (-9, 9)),
                    (a, b),
                ),
                (
                    "normalized mutual information",
                    (p, q) -> nmi_loss(p, q; intensity_range = (-9, 9)),
                    (p, q) -> MR._nmi_loss_impl(p, q, 64, 1.0, (-9, 9)),
                    (a, b),
                ),
                (
                    "sampling",
                    grid_sample,
                    (p, g) -> MR._grid_sample_3d(p, g, zeros_, yes, bilinear),
                    (a, 1.05 .* grid),
                ),
                (
                    "sampling, edge held",
                    (p, g) -> grid_sample(p, g; padding_mode = :border),
                    (p, g) -> MR._grid_sample_3d(p, g, border, yes, bilinear),
                    (a, 1.05 .* grid),
                ),
                (
                    "sampling in 2D",
                    grid_sample,
                    (p, g) -> MR._grid_sample_2d(p, g, zeros_, yes, bilinear),
                    (a2, grid2),
                ),
                (
                    "affine grid",
                    t -> affine_grid(t, n),
                    t -> MR._affine_grid_3d(t, n, yes),
                    (theta,),
                ),
                (
                    "affine parameters",
                    compose_affine,
                    MR._compose_affine_3d,
                    (
                        randn(rng, 3, 2),
                        randn(rng, 3, 3, 2),
                        1 .+ rand(rng, 3, 2),
                        rand(rng, 3, 2),
                    ),
                ),
                (
                    "elasticity",
                    linear_elasticity,
                    u -> MR._boxed(MR._total_elasticity(u, 2.0, 1.0) / (length(u) ÷ 3), u),
                    (v,),
                ),
            )
            w = randn(rng, size(f(x...))...)
            hand, alone = slopes(f, w, x...), slopes(plain, w, x...)
            @testset "$name" for (p, q) in zip(hand, alone)
                @test p ≈ q rtol = 1.0e-9 atol = 1.0e-12
            end
        end
    end

    # losses as a user would write them, without a word about gradients
    centred(x) = x .- sum(x) / length(x)
    mine = [
        "mean square" => (m, s) -> sum(abs2, m .- s) / length(m),
        "smooth absolute" => (m, s) -> sum(sqrt.((m .- s).^2 .+ 0.01f0)) / length(m),
        "correlation" =>
            (m, s) -> 1 -
                sum(centred(m) .* centred(s)) /
                    sqrt(sum(abs2, centred(m)) * sum(abs2, centred(s))),
        "a number in a closure" =>
            (m, s) -> (k = sum(m) / length(m); sum(x -> (x - k)^2, m) + k * sum(s)),
        "scaled to its range" =>
            (m, s) -> (l = minimum(m); u = maximum(m); sum(((m .- l) ./ (u - l) .- s).^2)),
        "two together" => (m, s) -> mse_loss(m, s)[1] + 0.1f0 * ncc_loss(m, s)[1],
    ]
    @testset "a loss of the user: $name" for (name, loss) in mine
        value, d = loss_and_gradient(loss, a, b)
        u = randn(rng, size(a)...)
        h = 1.0e-6
        @test value ≈ loss(a, b)
        @test dot(d, u) ≈ (loss(a .+ h .* u, b) - loss(a .- h .* u, b)) / 2h rtol = 1.0e-4
        for D in DEVICES
            D === Array && continue
            value_gpu, g = loss_and_gradient(loss, D(Float32.(a)), D(Float32.(b)))
            @test g isa D
            @test value_gpu ≈ value rtol = 1.0e-4
            @test Array(g) ≈ d rtol = 1.0e-3
        end
    end

    @testset "a point of the grid beyond the images weighs nothing" begin
        far = fill(3.0, 3, 2, 2, 2, 1)
        @test all(iszero, slopes(grid_sample, ones(2, 2, 2, 1, 1), a, far)[1])
    end
    @testset "what cannot be done says so" begin
        @test_throws Exception loss_and_gradient((m, s) -> m .- s, a, b)
        for D in DEVICES
            D === Array && continue
            p, q = D(Float32.(a)), D(Float32.(b))
            @test_throws Exception loss_and_gradient(
                (m, s) -> sum(sum(m .- s; dims = 1)),
                p,
                q,
            )
            @test_throws Exception loss_and_gradient(
                (m, s) -> (
                    x = 0.0f0;
                    for (i, j) in zip(m, s)
                        x += i * j
                    end;
                    x
                ),
                p,
                q,
            )
        end
    end

    # the same loss, once built in and once written by hand, must give the same fit
    @testset "a fit by a loss of the user" begin
        mean_square = (p, q) -> sum(abs2, p .- q) / length(p)
        T = Float32
        shift = reshape(T[1 0 0 0.08; 0 1 0 -0.06; 0 0 1 0.05], 3, 4, 1)
        for D in DEVICES
            s = D(T.(a))
            m = grid_sample(s, affine_grid(D(shift), n); padding_mode = :border)
            before = mse_loss(Array(m), Array(s))[1]
            fit(make, loss) = (
                Random.seed!(1);
                r = register(make(), m, s; loss_fn = loss);
                Array(r isa Tuple ? r[1] : r)
            )
            affine() = AffineRegistration{T}(;
                scales = (2, 1),
                iterations = (40, 40),
                learning_rate = T(0.01),
                array_type = D,
            )
            # the images are blurred by sigma_img * 200 / smallest side: the usual 0.2 suits 200 voxels, and would wipe out these 11
            syn() = SyNRegistration{T}(;
                scales = (2, 1),
                iterations = (10, 10),
                sigma_img = T(0.02),
                verbose = false,
                array_type = D,
            )
            for make in (affine, syn)
                ours, mine = fit(make, mse_loss), fit(make, mean_square)
                @test mse_loss(ours, Array(s))[1] < 0.6 * before
                @test mine ≈ ours rtol = 1.0e-2
            end
        end
    end
end
