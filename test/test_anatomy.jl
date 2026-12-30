# Registration by anatomy: gradients against finite differences, and a known motion found again. No Python needed.
using MedicalImageRegistration, LinearAlgebra, Random, Statistics, Test
const MA = MedicalImageRegistration

"A body in mm: a heart of two chambers in fat, a tube on it, lung around. Contrast fills the chambers and the tube."
function phantom(x, y, z, contrast)
    heart = ((x - 40) / 26)^2 + ((y - 42) / 22)^2 + ((z - 38) / 24)^2
    left = ((x - 48) / 11)^2 + ((y - 42) / 12)^2 + ((z - 38) / 14)^2
    right = ((x - 28) / 9)^2 + ((y - 40) / 12)^2 + ((z - 38) / 13)^2
    tube = abs(sqrt(((x - 40) / 28)^2 + ((y - 42) / 24)^2) - 1) * 26 < 1.6 &&
        abs(z - 38 - 4sin(x / 9)) < 1.6
    blood = contrast ? 380.0 : 42.0
    left < 1 && return (blood, 1)
    right < 1 && return (blood, 2)
    heart < 1 && return (contrast ? 95.0 : 48.0, 3)
    tube && return (blood, 0)
    heart < 1.6 && return (-95.0, 0)
    return (-820.0, 0)
end
const TURN = [cosd(5) -sind(5) 0; sind(5) cosd(5) 0; 0 0 1]
"Where a point of the plain scan lies in the contrast scan: turned, shifted, and squeezed near the middle."
function motion(x)
    c = [40.0, 42, 38]
    y = TURN * (x - c) + c + [5.0, -4, 6]
    return y + 0.16 .* (y - c) .* exp(-sum(abs2, (y - c) ./ 24))
end
function phantom_pair(T = Float32)
    rng = Xoshiro(3)
    sm, ss = (1.0, 1.0, 1.0), (1.0, 1.0, 3.0)
    a, la = zeros(T, 81, 85, 77), zeros(UInt8, 81, 85, 77)
    for c in CartesianIndices(a)
        a[c], la[c] = phantom(((Tuple(c) .- 1) .* sm)..., true)
    end
    b, lb = zeros(T, 81, 85, 26), zeros(UInt8, 81, 85, 26)
    for c in CartesianIndices(b)
        b[c], lb[c] = phantom(motion(collect((Tuple(c) .- 1) .* ss))..., false)
    end
    b .+= 12 .* randn(rng, T, size(b))
    wrap(v, s) = PhysicalImage(reshape(v, size(v)..., 1, 1); spacing = s)
    t = 0:0.05:2pi
    truth = reduce(
        hcat,
        [[40 + 21cos(q), 42 + 18sin(q), 38 + 8sin(2q)] for q in t],
    ) # in the plain scan
    return wrap(a, sm), wrap(b, ss), la, lb, reduce(hcat, motion.(eachcol(truth))), truth
end

@testset "Registration by anatomy" begin
    @testset "the force on the nodes against finite differences" begin
        T, rng = Float64, Xoshiro(5)
        n, C = (7, 6, 6), 3
        gu = MA._Grid{T}(n, (4.0, 4.0, 4.0), (-2.0, -2.0, -2.0))
        gs, gm = MA._Grid{T}((9, 8, 8), (2.0, 2.0, 2.0), (1.0, 1.0, 1.0)),
            MA._Grid{T}((13, 12, 12), (2.0, 2.0, 2.0), (-3.0, -3.0, -3.0))
        smooth(a) = (
            for d in 2:4
                a = (
                    a .+
                        circshift(a, ntuple(e -> e == d ? 1 : 0, 4)) .+
                        circshift(a, ntuple(e -> e == d ? -1 : 0, 4))
                ) ./
                    3
            end;
            a
        )
        S, M = smooth(rand(rng, C, gs.n...)), smooth(rand(rng, C, gm.n...))
        A = [1.02 0.03 0 0.4; -0.02 0.98 0.01 -0.3; 0 0.02 1.01 0.2; 0 0 0 1]
        w, focus = (1.0, 0.5, 2.0), rand(rng, n...)
        v = smooth(randn(rng, 3, n...)) .* 0.5
        stages = [zero(v) for _ in 0:5]
        force, buffer, tmp = zero(v), zeros(length(v) + 512), zero(v)
        loss(v) = MA._sweep!(
            force,
            buffer,
            MA._own(buffer),
            S,
            M,
            MA._exponential!(stages, v, n, 1),
            gs,
            gm,
            gu,
            A,
            w,
            focus,
        )[1] +
            sum(sum(abs2, diff(v; dims = d)) for d in 2:4) * 0.3 / prod(n)
        loss(v)
        MA._∇exponential!(force, tmp, MA._own(force), stages, n, 1)
        MA._roughness!(force, v, n, 0.3)
        g = copy(force)
        ds = [smooth(randn(rng, 3, n...)) for _ in 1:8]
        h = 1.0e-6
        truth = [(loss(v .+ h .* d) - loss(v .- h .* d)) / 2h for d in ds]
        @test norm([dot(g, d) for d in ds] - truth) < 1.0e-4 * norm(truth)
    end

    moving, static, lm, ls, points, truth = phantom_pair()
    error_mm(reg) = median(norm.(eachcol(transform_points(reg, points) - truth)))
    before = median(norm.(eachcol(points - truth)))
    @testset "$name" for (name, kw, most) in (
            ("with label maps", (; moving_labels = lm, static_labels = ls), 1.0),
            # the phantom's outline is nearly round, so without the chambers its turn is hardly seen
            ("by the images alone", (;), 2.0),
            ("around points", (; around = points), 2.0),
        )
        reg = register_anatomy(moving, static; kw...)
        e = error_mm(reg)
        println(
            "  ",
            name,
            ": ",
            round(before, digits = 2),
            " mm before, ",
            round(e, digits = 2),
            " mm after, smallest volume change ",
            round(minimum(volume_change(reg)), digits = 2),
        )
        @test before > 6
        @test e < most
        @test minimum(volume_change(reg)) > 0
        # there and back
        @test maximum(
            abs,
            transform_points(
                reg,
                transform_points(reg, points);
                direction = :static_to_moving,
            ) -
                points,
        ) <
            1.0e-2
        carried = transform_labels(reg, lm)
        @test eltype(carried) == UInt8 && issubset(unique(carried), 0:3)
        @test 2count((carried .> 0) .& (ls .> 0)) /
            (count(>(0), carried) + count(>(0), ls)) >
            0.93
        @test size(transform_image(reg, moving)) == size(ls)
        kept = transform_image(reg, moving; interpolation = :nearest, outside = -1000)
        @test size(kept) == size(ls) && issubset(Set(kept), push!(Set(moving.data), -1000))
        @test_throws ArgumentError transform_image(reg, moving; interpolation = :cubic)
    end
    @testset "plain (X, Y, Z) volumes" begin
        plain(p) = PhysicalImage(
            p.data[:, :, :, 1, 1];
            spacing = p.spacing,
            origin = p.origin,
        )
        a, b = plain(moving), plain(static)
        @test size(a) == size(moving) &&
            a.data == moving.data &&
            a.spacing == moving.spacing
        one_, two = register_anatomy(a, b; moving_labels = lm, static_labels = ls),
            register_anatomy(moving, static; moving_labels = lm, static_labels = ls)
        @test transform_points(one_, points) ≈ transform_points(two, points) atol = 1.0e-3
        @test size(transform_image(one_, a)) == size(ls)
        @test size(transform_labels(one_, lm)) == size(ls)
    end
    @testset "the other way, and maps" begin
        reg = register_anatomy(moving, static; moving_labels = lm, static_labels = ls)
        back = inv(reg)
        @test maximum(
            abs,
            transform_points(back, points; direction = :static_to_moving) -
                transform_points(reg, points),
        ) <
            0.2
        @test maximum(
            abs,
            transform_points(back, truth) -
                transform_points(reg, truth; direction = :static_to_moving),
        ) <
            0.2
        @test 2count((transform_labels(back, ls) .> 0) .& (lm .> 0)) /
            (count(>(0), transform_labels(back, ls)) + count(>(0), lm)) >
            0.93
        flow = ifelse.(lm .== 3, 2.5f0, NaN32) # a map that ends at the edge of the muscle
        carried = transform_image(reg, flow; outside = NaN)
        @test all(v -> isnan(v) || v ≈ 2.5f0, carried)
        @test 0.8 < count(!isnan, carried) / count(==(3), transform_labels(reg, lm)) < 1.25
        @test_throws ArgumentError transform_image(reg, flow[1:end - 1, :, :])
        @test_throws ArgumentError transform_labels(reg, lm[1:end - 1, :, :])
    end
    @testset "scans as they come" begin
        a, b, mm, ss = moving.data[:, :, :, 1, 1],
            static.data[:, :, :, 1, 1],
            moving.spacing,
            static.spacing
        whole = PhysicalImage(round.(Int16, a); spacing = (0.8, 0.8, 0.5))
        @test eltype(whole) == Float32 &&
            whole.spacing == (0.8f0, 0.8f0, 0.5f0) &&
            whole.data[:, :, :, 1, 1] == round.(a)
        @test_throws ArgumentError PhysicalImage(a; spacing = (1, 1, 0))
        damaged = copy(a)
        damaged[1:997:end] .= NaN32           # missing values
        damaged[1:3, :, :] .= -3024           # outside the round scan
        damaged[60:63, 40:43, 30:36] .= 30000 # metal
        for (m, s) in ((round.(Int16, a), round.(Int16, b)), (a, Float64.(b)), (damaged, b))
            @test error_mm(register_anatomy(
                PhysicalImage(m; spacing = mm),
                PhysicalImage(s; spacing = ss),
            )) <
                2
        end
        away = [400, -300, 900]
        reg = @test_logs (:warn, r"do not overlap") match_mode = :any register_anatomy(
            moving,
            PhysicalImage(b; spacing = ss, origin = Tuple(away)),
        )
        @test median(norm.(eachcol(transform_points(reg, points) - truth .- away))) < 2
        @test_throws ArgumentError register_anatomy(
            moving,
            static;
            moving_labels = Int16.(lm) .* Int16(100),
            static_labels = Int16.(ls) .* Int16(100),
        )
    end
    @testset "a loss of the user: $name" for (name, loss, most) in (
            ("mean square", (m, s) -> sum(abs2, m .- s) / length(m), 2.0),
            ("local correlation", ncc_loss, 3.0),
        )
        for D in (@isdefined(DEVICES) ? DEVICES : [Array])
            on(p) = PhysicalImage(D(p.data); spacing = p.spacing)
            seconds = @elapsed reg = register_anatomy(on(moving), on(static); loss)
            e = error_mm(reg)
            println(
                "  ",
                name,
                " on ",
                D,
                ": ",
                round(e, digits = 2),
                " mm after, ",
                round(seconds, digits = 1),
                " s with compilation",
            )
            @test e < most
            @test minimum(volume_change(reg)) > 0
        end
    end
end
