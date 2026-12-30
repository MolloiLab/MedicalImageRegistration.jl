# The gradients of the deformable registration against central finite differences (CPU, Float64). No Python needed.
using MedicalImageRegistration, LinearAlgebra, Random, Test
const MIR = MedicalImageRegistration

@testset "SyN gradients" begin
    rng = Xoshiro(1)
    n = (14, 13, 12)
    smooth(a, s = 1.5) = MIR.gauss_smoothing(a, s; kernel_size = (7, 7, 7))
    x, y = (5 .* smooth(randn(rng, n..., 1, 1)) for _ in 1:2)
    x2, y2 = (abs.(smooth(randn(rng, n..., 2, 1))) .* 2 for _ in 1:2)
    v, w = (0.6 .* smooth(randn(rng, n..., 3, 1), 2.0) for _ in 1:2)
    dirs = [(smooth(randn(rng, n..., 3, 1)), smooth(randn(rng, n..., 3, 1))) for _ in 1:8]
    h = 1.0e-5
    agree(code, truth; rtol) = @test norm(code - truth) <= rtol * norm(truth)

    @testset "transpose of the smoothing" begin
        a, b = randn(rng, n..., 3, 1), randn(rng, n..., 3, 1)
        @test dot(b, gauss_smoothing(a, 1.3)) ≈ dot(MIR._∇gauss_smoothing(b, 1.3), a)
    end
    @testset "elasticity" begin
        g = zero(v)
        MIR._∇linear_elasticity!(g, [1.0], v, 2.0, 1.0)
        e(u) = sum(linear_elasticity(u))
        agree(
            [dot(g, d[1]) for d in dirs],
            [(e(v .+ h .* d[1]) - e(v .- h .* d[1])) / 2h for d in dirs];
            rtol = 1.0e-6,
        )
    end
    @testset "whole loss, $name" for (name, f, p, q, rtol) in (
            ("mse", mse_loss, x, y, 1.0e-3),
            ("ncc", ncc_loss, x, y, 1.0e-3),
            ("dice, two channels", dice_loss, x2, y2, 1.0e-3),
        )
        reg = SyNRegistration{Float64}(
            lambda_ = 1.0e-3,
            sigma_flow = 1.0,
            sigma_img = 0.0,
            verbose = false,
        )
        g, k = zero(v), zero(v)
        total(a, b) = (
            (l, r) = MIR._syn_loss_and_gradients!(zero(v), zero(v), p, q, a, b, reg, f);
            l + reg.lambda_ * r
        )
        MIR._syn_loss_and_gradients!(g, k, p, q, v, w, reg, f)
        truth = [
            (
                total(v .+ h .* d[1], w .+ h .* d[2]) -
                    total(v .- h .* d[1], w .- h .* d[2])
            ) /
                2h
            for d in dirs
        ]
        agree([dot(g, d[1]) + dot(k, d[2]) for d in dirs], truth; rtol)
    end
    # The bins span the images' own extremes, which are held fixed here: the range itself is not differentiated.
    @testset "$f" for f in (mi_loss, nmi_loss)
        g, k = zero(x), zero(y)
        MIR._pull!(f, g, k, x, y)
        still(im, d) = (d[argmax(im)] = 0; d[argmin(im)] = 0; d)
        ds = [
            (
                still(x, smooth(randn(rng, n..., 1, 1))),
                still(y, smooth(randn(rng, n..., 1, 1))),
            )
            for _ in 1:8
        ]
        agree(
            [dot(g, d[1]) for d in ds],
            [(sum(f(x .+ h .* d[1], y)) - sum(f(x .- h .* d[1], y))) / 2h for d in ds];
            rtol = 1.0e-2,
        )
        agree(
            [dot(k, d[2]) for d in ds],
            [(sum(f(x, y .+ h .* d[2])) - sum(f(x, y .- h .* d[2]))) / 2h for d in ds];
            rtol = 1.0e-2,
        )
    end
    @testset "transform repeats what register did" begin
        reg = SyNRegistration{Float64}(
            scales = (2, 1),
            iterations = (10, 10),
            verbose = false,
        )
        xy, yx, = MIR.register(reg, x, y)
        @test MIR.transform(reg, x) ≈ xy
        @test MIR.transform(reg, y; direction = :inverse) ≈ yx
    end
end
