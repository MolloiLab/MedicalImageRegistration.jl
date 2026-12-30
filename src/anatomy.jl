# Registration of two scans of one body whose brightness differs: contrast CT (CCTA) to CT without contrast.
#
# What is different from `SyNRegistration`:
#  * everything is in mm, whatever the voxels are (3 mm slices against 0.5 mm);
#  * the window makes the scans alike: clipped to `window`, blood with and without contrast is the same tissue, and what is left is the
#    boundary to fat and air, which both scans show;
#  * any number of structures from two label maps pull together with the image, in one loss;
#  * the motion lives on a coarse grid of nodes (`node_mm`), so scaling and squaring costs next to nothing, and one loop over the voxels
#    samples the motion, the image and every structure, and returns the force on the nodes. Nothing of the size of the image is allocated
#    during the fit.
#
# The motion is the exponential of a stationary velocity, so it has an inverse, and points can be carried both ways.
# One loop body (`_voxel!`) serves the graphics card (atomic adds) and the CPU (each thread adds into its own nodes).

# ============================================================================
# Running a loop body on either device, and adding into shared memory
# ============================================================================

struct _Atomic end # many threads add into one array
struct _Plain end  # the array belongs to this thread
@inline _add!(::_Atomic, a, i, x) = (Atomix.@atomic a[i] += x; nothing)
@inline _add!(::_Plain, a, i, x) = (@inbounds a[i] += x; nothing)

# f(mode, target, index) for every index in 1:n, where f may add anywhere into target
function _each_adding!(f::F, target::AbstractArray, own, n::Int, like = target) where {F}
    _each(i -> f(_Atomic(), target, i), n, like)
    return target
end
function _each_adding!(
    f::F,
    target::Array,
    own::Vector{<:Array},
    n::Int,
    like = target,
) where {F}
    parts = length(own)
    @sync for t in 1:parts
        Threads.@spawn begin
            mine = own[t]
            fill!(mine, zero(eltype(mine)))
            for i in (((t - 1) * n) ÷ parts + 1):((t * n) ÷ parts)
                f(_Plain(), mine, i)
            end
        end
    end
    @inbounds for t in 1:parts
        mine = own[t]
        @simd for i in eachindex(target, mine)
            target[i] += mine[i]
        end
    end
    return target
end
_own(a::Array) = [_new(a) for _ in 1:Threads.nthreads()]
_own(a::AbstractArray) = nothing

@inline _mix(a::T, b::T, w) where {T <: Tuple} = map((p, q) -> muladd(w, q - p, p), a, b)
@inline _read(a, i, ::Val{C}) where {C} = ntuple(c -> @inbounds(a[i + c]), Val(C))
@inline _ijk(idx, n1, n2) = (q = idx - 1; (q % n1, (q ÷ n1) % n2, q ÷ (n1 * n2))) # from 0

# the 8 corners around the 0-based position (x, y, z) of an array (C, n1, n2, n3): value and slopes per voxel
@inline function _corners(n::NTuple{3, Int}, p::NTuple{3, T}) where {T}
    i = map((q, m) -> clamp(unsafe_trunc(Int, q), 0, m - 2), p, n)
    return i, map((q, k) -> q - T(k), p, i)
end
@inline function _value(a, n, p, vc::Val{C}) where {C}
    (i, j, k), (fx, fy, fz) = _corners(n, p)
    s1, s2, s3 = C, C * n[1], C * n[1] * n[2]
    o = i * s1 + j * s2 + k * s3
    c0 = _mix(
        _mix(_read(a, o, vc), _read(a, o + s1, vc), fx),
        _mix(_read(a, o + s2, vc), _read(a, o + s1 + s2, vc), fx),
        fy,
    )
    o += s3
    c1 = _mix(
        _mix(_read(a, o, vc), _read(a, o + s1, vc), fx),
        _mix(_read(a, o + s2, vc), _read(a, o + s1 + s2, vc), fx),
        fy,
    )
    return _mix(c0, c1, fz)
end
@inline function _value_and_slopes(a, n, p, vc::Val{C}) where {C}
    (i, j, k), (fx, fy, fz) = _corners(n, p)
    s1, s2, s3 = C, C * n[1], C * n[1] * n[2]
    o = i * s1 + j * s2 + k * s3
    a000, a100, a010, a110 = _read(a, o, vc),
        _read(a, o + s1, vc),
        _read(a, o + s2, vc),
        _read(a, o + s1 + s2, vc)
    o += s3
    a001, a101, a011, a111 = _read(a, o, vc),
        _read(a, o + s1, vc),
        _read(a, o + s2, vc),
        _read(a, o + s1 + s2, vc)
    c00, c10, c01, c11 = _mix(a000, a100, fx),
        _mix(a010, a110, fx),
        _mix(a001, a101, fx),
        _mix(a011, a111, fx)
    c0, c1 = _mix(c00, c10, fy), _mix(c01, c11, fy)
    dx = _mix(
        _mix(map(-, a100, a000), map(-, a110, a010), fy),
        _mix(map(-, a101, a001), map(-, a111, a011), fy),
        fz,
    )
    dy = _mix(map(-, c10, c00), map(-, c11, c01), fz)
    return _mix(c0, c1, fz), dx, dy, map(-, c1, c0)
end
# add g (3 numbers) to the 8 nodes around p, by their weights
@inline function _spread!(mode, f, n, p::NTuple{3, T}, g::NTuple{3, T}) where {T}
    (i, j, k), (fx, fy, fz) = _corners(n, p)
    s1, s2, s3 = 3, 3 * n[1], 3 * n[1] * n[2]
    o = i * s1 + j * s2 + k * s3
    for c in 0:1, b in 0:1, a in 0:1
        w = (a == 0 ? 1 - fx : fx) * (b == 0 ? 1 - fy : fy) * (c == 0 ? 1 - fz : fz)
        q = o + a * s1 + b * s2 + c * s3
        _add!(mode, f, q + 1, w * g[1])
        _add!(mode, f, q + 2, w * g[2])
        _add!(mode, f, q + 3, w * g[3])
    end
    return nothing
end

# ============================================================================
# Grids in mm, and the scans at one level
# ============================================================================

struct _Grid{T}
    n::NTuple{3, Int}
    mm::NTuple{3, T}
    first::NTuple{3, T}
end
_grid(first_, last_, mm, ::Type{T}) where {T} = _Grid{T}(
    ntuple(d -> max(4, ceil(Int, (last_[d] - first_[d]) / mm) + 1), 3),
    ntuple(_ -> T(mm), 3),
    T.(Tuple(first_)),
)
_last(g::_Grid) = g.first .+ (g.n .- 1) .* g.mm

@inline _tally(acc::NTuple{C, T}, w::T, h::T, at::Int) where {C, T} = ntuple(
    c -> acc[c] + (c == 1 ? w * h : c == at ? w : zero(T)),
    Val(C),
)

"""
One level of a scan: channel 1 the image, clipped to `window` and scaled to 0..1, then one channel per structure with the share of
the voxel it fills. Each level voxel is the mean over its own extent, so thin slices are averaged and thick slices interpolated.
"""
function _level(
    img::AbstractArray{T, 3},
    lab,
    channel_of,
    ::Val{C},
    from::_Grid{T},
    to::_Grid{T},
    window,
) where {T, C}
    out = _new(img, T, C, to.n...)
    sub = ntuple(d -> max(1, round(Int, to.mm[d] / from.mm[d])), 3)
    lo, scale = T(window[1]), one(T) / T(window[2] - window[1])
    share = one(T) / prod(sub)
    n, nt, ratio = from.n, to.n, to.mm ./ from.mm
    start = (to.first .- from.first) ./ from.mm
    _each(prod(nt), out) do idx
        v = _ijk(idx, nt[1], nt[2])
        acc = ntuple(_ -> zero(T), Val(C))
        for c in 1:sub[3], b in 1:sub[2], a in 1:sub[1]
            p = ntuple(
                d -> clamp(
                    start[d] +
                        ratio[d] *
                            (T(v[d]) + (T((a, b, c)[d]) - T(0.5)) / T(sub[d]) - T(0.5)),
                    zero(T),
                    T(n[d] - 1),
                ),
                Val(3),
            )
            (i, j, k), (fx, fy, fz) = _corners(n, p)
            for e3 in 0:1, e2 in 0:1, e1 in 0:1
                w = share *
                    (e1 == 0 ? 1 - fx : fx) *
                    (e2 == 0 ? 1 - fy : fy) *
                    (e3 == 0 ? 1 - fz : fz)
                q = i + e1 + n[1] * (j + e2 + n[2] * (k + e3)) + 1
                raw = @inbounds img[q]
                h = isnan(raw) ?
                    zero(T) :
                    clamp(
                        (raw - lo) * scale,
                        zero(T),
                        one(T),
                    ) # a missing value counts as air
                at = lab === nothing ?
                    0 :
                    Int(@inbounds channel_of[Int(@inbounds lab[q]) + 1])
                acc = _tally(acc, w, h, at)
            end
        end
        for ch in 1:C
            @inbounds out[(idx - 1) * C + ch] = acc[ch]
        end
    end
    return out
end

# ============================================================================
# The motion on the nodes: smoothing, exponential, and their reverse passes
# ============================================================================

"Gaussian over the nodes, nothing outside them: a symmetric matrix, so it is its own transpose."
function _smooth_nodes!(out, tmp, a, n, kernel, r)
    _smooth_axis!(tmp, a, n, kernel, r, Val(1))
    _smooth_axis!(out, tmp, n, kernel, r, Val(2))
    _smooth_axis!(tmp, out, n, kernel, r, Val(3))
    copyto!(out, tmp)
    return out
end
function _smooth_axis!(out::AbstractArray{T}, a, n, kernel, r, ::Val{A}) where {T, A}
    stride_ = A == 1 ? 3 : A == 2 ? 3n[1] : 3n[1] * n[2]
    _each(prod(n), out) do idx
        at = _ijk(idx, n[1], n[2])[A]
        s = ntuple(_ -> zero(T), Val(3))
        for o in max(-r, -at):min(r, n[A] - 1 - at)
            w = @inbounds kernel[o + r + 1]
            v = _read(a, (idx - 1) * 3 + o * stride_, Val(3))
            s = map((p, q) -> muladd(w, q, p), s, v)
        end
        for c in 1:3
            @inbounds out[(idx - 1) * 3 + c] = s[c]
        end
    end
    return out
end

"u[end] = the displacement (in nodes) of the exponential of v, by squaring; every stage is kept for the reverse pass."
function _exponential!(u, v, n, sign_)
    T = eltype(v)
    u[1] .= v .* (T(sign_) / T(2)^(length(u) - 1))
    for k in 1:length(u) - 1
        _double!(u[k + 1], u[k], n)
    end
    return u[end]
end
@inline _held(p, n, ::Type{T}) where {T} = map((q, m) -> clamp(q, zero(T), T(m - 1)), p, n)
function _double!(out::AbstractArray{T}, a, n) where {T}
    _each(prod(n), out) do idx
        d = _read(a, (idx - 1) * 3, Val(3))
        w = _value(a, n, _held(T.(_ijk(idx, n[1], n[2])) .+ d, n, T), Val(3))
        for c in 1:3
            @inbounds out[(idx - 1) * 3 + c] = d[c] + w[c]
        end
    end
    return out
end
"The force on the displacement becomes the force on the velocity. Leaves it in g."
function _∇exponential!(g::AbstractArray{T}, tmp, own, u, n, sign_) where {T}
    for k in length(u) - 1:-1:1
        a = u[k]
        fill!(tmp, zero(T))
        _each_adding!(tmp, own, prod(n)) do mode, f, idx
            o = (idx - 1) * 3
            d, b = _read(a, o, Val(3)), _read(g, o, Val(3))
            p = T.(_ijk(idx, n[1], n[2])) .+ d
            q = _held(p, n, T)
            _, dx, dy, dz = _value_and_slopes(a, n, q, Val(3))
            inside = map(==, p, q)
            s = (
                inside[1] ? sum(b .* dx) : zero(T),
                inside[2] ? sum(b .* dy) : zero(T),
                inside[3] ? sum(b .* dz) : zero(T),
            )
            for c in 1:3
                _add!(mode, f, o + c, b[c] + s[c])
            end
            _spread!(mode, f, n, q, b)
        end
        copyto!(g, tmp)
    end
    g .*= T(sign_) / T(2)^(length(u) - 1)
    return g
end

"Mean squared slope of v over the nodes (a strain: no unit), and its gradient added to g."
function _roughness!(g, v::AbstractArray{T}, n, weight) where {T}
    w = T(weight) / T(prod(n))
    _each(prod(n), g) do idx
        at = _ijk(idx, n[1], n[2])
        o = (idx - 1) * 3
        me = _read(v, o, Val(3))
        s = ntuple(_ -> zero(T), Val(3))
        for (d, step) in ((1, 3), (2, 3n[1]), (3, 3n[1] * n[2]))
            at[d] > 0 && (s = s .+ me .- _read(v, o - step, Val(3)))
            at[d] < n[d] - 1 && (s = s .+ me .- _read(v, o + step, Val(3)))
        end
        for c in 1:3
            @inbounds g[o + c] += 2w * s[c]
        end
    end
    return g
end

# ============================================================================
# The one loop over the voxels
# ============================================================================

"A voxel of the static level (index from 1): where it lies among the nodes, and where it goes in the moving level, both from 0."
@inline function _where(idx, u, ns, nu, to_nodes, step, B::NTuple{12, T}) where {T}
    p = to_nodes .+ T.(_ijk(idx, ns[1], ns[2])) .* step
    z = p .+ _value(u, nu, p, Val(3))
    return p,
        (
            B[1] * z[1] + B[2] * z[2] + B[3] * z[3] + B[4],
            B[5] * z[1] + B[6] * z[2] + B[7] * z[3] + B[8],
            B[9] * z[1] + B[10] * z[2] + B[11] * z[3] + B[12],
        )
end
@inline _within(q, n) = q[1] >= 0 &&
    q[2] >= 0 &&
    q[3] >= 0 &&
    q[1] <= n[1] - 1 &&
    q[2] <= n[2] - 1 &&
    q[3] <= n[3] - 1

"""
Loss at one voxel of the static level and its force on the nodes: sample the motion, go through the affine map into the moving level,
sample every channel with its slopes, compare. Voxels that leave the moving scan do not count.
"""
@inline function _voxel!(
    mode,
    f,
    idx,
    S,
    M,
    u,
    ns::NTuple{3, Int},
    nm::NTuple{3, Int},
    nu::NTuple{3, Int},
    to_nodes,
    step,
    B::NTuple{12, T},
    w::NTuple{C, T},
    focus,
    nf,
) where {T, C}
    p, q = _where(idx, u, ns, nu, to_nodes, step, B)
    _within(q, nm) || return nothing
    m, dx, dy, dz = _value_and_slopes(M, nm, q, Val(C))
    r = map(-, m, _read(S, (idx - 1) * C, Val(C)))
    at = focus === nothing ? one(T) : _value(focus, nu, p, Val(1))[1]
    rw = map((a, b) -> a * b * at, w, r)
    gx, gy, gz = 2sum(map(*, rw, dx)), 2sum(map(*, rw, dy)), 2sum(map(*, rw, dz))
    _spread!(
        mode,
        f,
        nu,
        p,
        (
            B[1] * gx + B[5] * gy + B[9] * gz,
            B[2] * gx + B[6] * gy + B[10] * gz,
            B[3] * gx + B[7] * gy + B[11] * gz,
        ),
    )
    c = nf + 2 * (idx % 256) # the loss and the weight that counted, over 256 places
    _add!(mode, f, c + 1, sum(map(*, rw, r)))
    _add!(mode, f, c + 2, at)
    return nothing
end

# nodes -> mm -> moving mm -> moving level voxels, and static level voxels -> nodes, all from 0
function _maps(::Type{T}, gs, gm, gu, A) where {T}
    B = ntuple(12) do e
        r, c = (e - 1) ÷ 4 + 1, (e - 1) % 4 + 1
        s = c <= 3 ?
            A[r, c] * gu.mm[c] :
            A[r, 1] * gu.first[1] +
                A[r, 2] * gu.first[2] +
                A[r, 3] * gu.first[3] +
                A[r, 4] -
                gm.first[r]
        T(s / gm.mm[r])
    end
    return B, T.((gs.first .- gu.first) ./ gu.mm), T.(gs.mm ./ gu.mm)
end

"The loss (mean over the voxels that count) of motion `u`, and the force on the nodes in `force`. `every` > 1 takes one voxel in `every`."
function _sweep!(force, buffer, own, S, M, u, gs, gm, gu, A, w, focus; every = 1, start = 0)
    T = eltype(u)
    B, to_nodes, step = _maps(T, gs, gm, gu, A)
    ns, nm, nu, nf = gs.n, gm.n, gu.n, length(force)
    total = prod(ns)
    fill!(buffer, zero(T))
    _each_adding!(buffer, own, total ÷ every, S) do mode, f, i
        idx = every == 1 ? i : (i - 1) * every + 1 + (start + 7919 * (i - 1)) % every
        _voxel!(mode, f, idx, S, M, u, ns, nm, nu, to_nodes, step, B, w, focus, nf)
    end
    tail = Array(view(buffer, nf + 1:nf + 512))
    counted = max(sum(@view tail[2:2:end]), one(T))
    copyto!(force, 1, buffer, 1, nf)
    force .*= one(T) / counted
    return sum(@view tail[1:2:end]) / counted, counted * every / total
end

"""
The same with a loss of the user for the images: the moved image is written out, Enzyme gives the slope of the loss at each of its
voxels, and one more pass brings those onto the nodes. The structures pull as before.
"""
function _sweep_by!(
    loss::L,
    force,
    buffer,
    own,
    S::AbstractArray{T},
    M,
    u,
    gs,
    gm,
    gu,
    A,
    w::NTuple{C, T},
    focus;
    slope = true,
) where {L, T, C}
    value, share = _sweep!(
        force,
        buffer,
        own,
        S,
        M,
        u,
        gs,
        gm,
        gu,
        A,
        ntuple(c -> c == 1 ? zero(T) : w[c], Val(C)),
        focus,
    )
    B, to_nodes, step = _maps(T, gs, gm, gu, A)
    ns, nm, nu, nf = gs.n, gm.n, gu.n, length(force)
    moved, still = _new(S, T, ns..., 1, 1), _new(S, T, ns..., 1, 1)
    _each(length(moved), moved) do idx
        _, q = _where(idx, u, ns, nu, to_nodes, step, B)
        @inbounds still[idx] = S[(idx - 1) * C + 1]
        # a voxel that leaves the moving scan takes the value it is compared with: no difference, no slope
        @inbounds moved[idx] = _within(q, nm) ? _value(M, nm, q, Val(C))[1] : still[idx]
    end
    slope || return value + w[1] * T(_called(loss, moved, still)), share
    mine, d = loss_and_gradient(loss, moved, still)
    fill!(buffer, zero(T))
    _each_adding!(buffer, own, length(moved), S) do mode, f, idx
        p, q = _where(idx, u, ns, nu, to_nodes, step, B)
        _within(q, nm) || return nothing
        _, dx, dy, dz = _value_and_slopes(M, nm, q, Val(C))
        t = w[1] * @inbounds d[idx]
        gx, gy, gz = t * dx[1], t * dy[1], t * dz[1]
        _spread!(
            mode,
            f,
            nu,
            p,
            (
                B[1] * gx + B[5] * gy + B[9] * gz,
                B[2] * gx + B[6] * gy + B[10] * gz,
                B[3] * gx + B[7] * gy + B[11] * gz,
            ),
        )
        return nothing
    end
    force .+= reshape(view(buffer, 1:nf), size(force))
    return value + w[1] * T(mine), share
end

function _adam_nodes!(x, g, m, s, k, rate, floor_)
    T = eltype(x)
    b1, b2 = T(0.9), T(0.99)
    c1, c2 = one(T) / (1 - b1^k), one(T) / (1 - b2^k)
    s .= b2 .* s .+ (1 - b2) .* g .* g
    m .= b1 .* m .+ (1 - b1) .* g
    # the floor, a share of the typical size, keeps nodes with nothing to pull on them still
    e = T(floor_) * sqrt(c2 * _total(s) / T(length(s))) + floatmin(T)
    x .-= T(rate) .* (c1 .* m) ./ (sqrt.(c2 .* s) .+ e)
    return x
end

# ============================================================================
# The result
# ============================================================================

"""
    AnatomyRegistration

What `register_anatomy` found. Positions are in mm (`origin + (index - 1) * spacing` of each scan). A point `x` of the static scan lies
at `A * (x + φ(x))` in the moving scan, with `φ` the motion on the nodes.

Use it with [`transform_points`](@ref), [`transform_image`](@ref), [`transform_labels`](@ref), [`volume_change`](@ref).
"""
struct AnatomyRegistration{T}
    A::Matrix{Float64} # static mm -> moving mm, 4 x 4, after the motion
    grid::_Grid{T}
    velocity::Array{T, 4}           # (3, nodes...), in nodes
    forward::Array{T, 4}            # φ, mm
    inverse::Array{T, 4}            # its inverse, mm
    losses::Vector{Vector{Float64}} # per level
    seconds::Dict{Symbol, Float64}
    moving::_Grid{T} # the voxels of the two scans
    static::_Grid{T}
end

"""
    inv(reg) -> AnatomyRegistration

The same motion the other way: what was `static` is now `moving`. One registration therefore serves both directions.
"""
function Base.inv(reg::AnatomyRegistration{T}) where {T}
    g, A, B = reg.grid, reg.A, inv(reg.A)
    R = A[1:3, 1:3]
    corners = [
        A * [ntuple(d -> c[d] == 1 ? g.first[d] : _last(g)[d], 3)..., 1]
        for c in CartesianIndices((2, 2, 2))
    ]
    to = _grid(
        Tuple(minimum(q -> q[d], corners) for d in 1:3),
        Tuple(maximum(q -> q[d], corners) for d in 1:3),
        g.mm[1] / 2,
        T,
    ) # finer nodes, so that little is lost
    velocity, forward, inverse = ntuple(_ -> Array{T}(undef, 3, to.n...), 3)
    Threads.@threads for c in CartesianIndices(to.n)
        x = (B * [(to.first .+ (Tuple(c) .- 1) .* to.mm)..., 1])[1:3]
        velocity[:, c] = -2 .* R * collect(_displaced(reg.velocity, g, x))
        forward[:, c] = R * collect(_displaced(reg.inverse, g, x))
        inverse[:, c] = R * collect(_displaced(reg.forward, g, x))
    end
    return AnatomyRegistration{T}(
        B,
        to,
        velocity,
        forward,
        inverse,
        reg.losses,
        reg.seconds,
        reg.static,
        reg.moving,
    )
end

# (3 x n) mm points moved by a field on the nodes, held at the edge
function _displaced(f::Array{T, 4}, g::_Grid{T}, x::AbstractVector) where {T}
    p = ntuple(d -> clamp((T(x[d]) - g.first[d]) / g.mm[d], zero(T), T(g.n[d] - 1)), 3)
    return _value(f, g.n, p, Val(3))
end

"""
    transform_points(reg, points; direction=:moving_to_static)

Carry points (3 x n, mm) from the moving scan to the static one, or back with `direction=:static_to_moving`. The way from moving to
static solves for the exact inverse of the motion the images are warped with, so the two directions agree.
"""
function transform_points(
    reg::AnatomyRegistration,
    points::AbstractMatrix;
    direction::Symbol = :moving_to_static,
)
    out = Matrix{Float64}(undef, size(points))
    R, t = reg.A[1:3, 1:3], reg.A[1:3, 4]
    if direction === :static_to_moving
        for i in axes(points, 2)
            x = points[:, i]
            out[:, i] = R * (x .+ _displaced(reg.forward, reg.grid, x)) .+ t
        end
    elseif direction === :moving_to_static
        Ri = inv(R)
        Threads.@threads for i in axes(points, 2)
            z = Ri * (points[:, i] .- t)
            x = z .+ _displaced(reg.inverse, reg.grid, z)
            for _ in 1:20
                step = z .- x .- _displaced(reg.forward, reg.grid, x)
                x = x .+ step
                maximum(abs, step) < 1.0e-4 && break
            end
            out[:, i] = x
        end
    else
        throw(ArgumentError("direction must be :moving_to_static or :static_to_moving"))
    end
    return out
end

# the label that fills most of the voxel, from the corners read at every place and their weights
@inline function _most_common(
    got::NTuple{M, Tuple{NTuple{8, E}, NTuple{8, T}}},
) where {M, E, T}
    first_ = got[1][1][1]
    all(g -> all(==(first_), g[1]), got) && return first_
    best, most = first_, zero(T)
    for g in got, a in 1:8
        l, total = g[1][a], zero(T)
        l == best && most > 0 && continue
        for h in got, b in 1:8
            total += ifelse(h[1][b] == l, h[2][b], zero(T))
        end
        if total > most
            best, most = l, total
        end
    end
    return best
end

@inline _as(::Type{E}, x) where {E <: Integer} = unsafe_trunc(E, round(x))
@inline _as(::Type{E}, x) where {E} = E(x)

# the weighted sum of the corners that hold a number, and their weight: a map that ends (NaN) keeps its own values up to its edge
@inline function _present(a, n, h::NTuple{3, T}) where {T}
    (i, j, k), f = _corners(n, h)
    total, weight = zero(T), zero(T)
    for e3 in 0:1, e2 in 0:1, e1 in 0:1
        w = (e1 == 0 ? 1 - f[1] : f[1]) *
            (e2 == 0 ? 1 - f[2] : f[2]) *
            (e3 == 0 ? 1 - f[3] : f[3])
        v = T(@inbounds a[i + e1 + n[1] * (j + e2 + n[2] * (k + e3)) + 1])
        there = !isnan(v)
        total += ifelse(there, w * v, zero(T))
        weight += ifelse(there, w, zero(T))
    end
    return total, weight
end
@inline function _mean_present(::Type{E}, got::NTuple{M, Tuple{T, T}}) where {E, M, T}
    total, weight = sum(first, got), sum(last, got)
    return weight >= T(0.499) * M ? _as(E, total / weight) : _as(E, T(NaN))
end

# The static voxels as means (or votes) over their own extent: `sub` places per axis, as many as the moving voxels are finer.
function _warp(
    reg::AnatomyRegistration,
    a::AbstractArray{E, 3},
    spacing,
    origin,
    to_size,
    to_spacing,
    to_origin,
    outside,
    labels::Bool,
) where {E}
    sub = ntuple(d -> clamp(round(Int, to_spacing[d] / spacing[d]), 1, 4), 3)
    f = _new(a, Float32, size(reg.forward))
    copyto!(f, Float32.(reg.forward))
    return _warp!(
        _new(a, to_size),
        Float32,
        reg,
        f,
        a,
        spacing,
        origin,
        to_spacing,
        to_origin,
        E(outside),
        Val(labels),
        Val(sub),
        Val(prod(sub)),
    )
end
function _warp!(
    out,
    ::Type{T},
    reg,
    f,
    a::AbstractArray{E, 3},
    spacing,
    origin,
    to_spacing,
    to_origin,
    miss::E,
    ::Val{L},
    ::Val{Sub},
    ::Val{M},
) where {T, E, L, Sub, M}
    gu, n, nt = reg.grid, size(a), size(out)
    A = ntuple(e -> T(reg.A[(e - 1) ÷ 4 + 1, (e - 1) % 4 + 1]), 12)
    ts, to, s, o, ufirst, umm = T.(to_spacing),
        T.(to_origin),
        T.(spacing),
        T.(origin),
        T.(gu.first),
        T.(gu.mm)
    nu = gu.n
    _each(length(out), out) do idx
        v = T.(_ijk(idx, nt[1], nt[2]))
        got = ntuple(Val(M)) do m
            at = _ijk(m, Sub[1], Sub[2])
            x = to .+ (v .+ (T.(at) .+ T(0.5)) ./ T.(Sub) .- T(0.5)) .* ts
            z = x .+ _value(f, nu, _held((x .- ufirst) ./ umm, nu, T), Val(3))
            y = (
                A[1] * z[1] + A[2] * z[2] + A[3] * z[3] + A[4],
                A[5] * z[1] + A[6] * z[2] + A[7] * z[3] + A[8],
                A[9] * z[1] + A[10] * z[2] + A[11] * z[3] + A[12],
            )
            q = (y .- o) ./ s
            inside = all(map((p, k) -> p >= -T(0.5) && p <= k - T(0.5), q, n))
            h = _held(q, n, T)
            if L
                (i, j, k), (fx, fy, fz) = _corners(n, h)
                ntuple(
                    e -> inside ?
                        @inbounds(a[
                            i +
                                (e - 1) % 2 +
                                n[1] * (j + ((e - 1) ÷ 2) % 2 + n[2] * (k + (e - 1) ÷ 4)) +
                                1,
                        ]) :
                        miss,
                    Val(8),
                ),
                    ntuple(
                        e -> (isodd(e) ? 1 - fx : fx) *
                            (((e - 1) ÷ 2) % 2 == 0 ? 1 - fy : fy) *
                            (e <= 4 ? 1 - fz : fz),
                        Val(8),
                    )
            else
                inside ?
                    _present(a, n, h) :
                    (isnan(miss) ? (zero(T), zero(T)) : (T(miss), one(T)))
            end
        end
        @inbounds out[idx] = L ? _most_common(got) : _mean_present(E, got)
    end
    return out
end

# every static voxel takes the one moving voxel nearest to its middle
function _warp_nearest!(
    out,
    ::Type{T},
    reg,
    f,
    a::AbstractArray{E, 3},
    spacing,
    origin,
    to_spacing,
    to_origin,
    miss::E,
) where {T, E}
    gu, n, nt = reg.grid, size(a), size(out)
    A = ntuple(e -> T(reg.A[(e - 1) ÷ 4 + 1, (e - 1) % 4 + 1]), 12)
    ts, to, s, o, ufirst, umm = T.(to_spacing),
        T.(to_origin),
        T.(spacing),
        T.(origin),
        T.(gu.first),
        T.(gu.mm)
    nu = gu.n
    _each(length(out), out) do idx
        x = to .+ T.(_ijk(idx, nt[1], nt[2])) .* ts
        z = x .+ _value(f, nu, _held((x .- ufirst) ./ umm, nu, T), Val(3))
        y = (
            A[1] * z[1] + A[2] * z[2] + A[3] * z[3] + A[4],
            A[5] * z[1] + A[6] * z[2] + A[7] * z[3] + A[8],
            A[9] * z[1] + A[10] * z[2] + A[11] * z[3] + A[12],
        )
        q = (y .- o) ./ s
        inside = all(map((p, k) -> p >= -T(0.5) && p <= k - T(0.5), q, n))
        i, j, k = map((p, m) -> clamp(unsafe_trunc(Int, floor(p + T(0.5))), 0, m - 1), q, n)
        @inbounds out[idx] = inside ? a[i + n[1] * (j + n[2] * k) + 1] : miss
    end
    return out
end

"""
    transform_image(reg, image; interpolation=:linear, outside=-1000)

An image on the voxels of the moving scan, carried onto those of the static one. `image` is the moving scan, or any map made from it,
such as blood flow: an (X, Y, Z) array or a [`PhysicalImage`](@ref). Returns an (X, Y, Z) array.

- `:linear` averages neighboring voxels, and averages over the extent of thick slices. It creates new values. Use it for viewing,
  subtraction, and maps. Voxels that are `NaN` are left out of the average, so a map keeps its values up to its edge.
- `:nearest` copies one moving voxel into each static voxel. Every value comes from the image, but voxels can be repeated or lost.

`outside` fills what the moving scan does not cover. Use `outside=NaN` for maps.

Moving a scan can change its calcium score, its noise, and its peaks. To measure, carry the labels with [`transform_labels`](@ref) and
measure on the scan itself.
"""
function transform_image(
    reg::AnatomyRegistration,
    image::AbstractArray{<:Real, 3};
    interpolation::Symbol = :linear,
    outside = -1000,
)
    interpolation in (:linear, :nearest) ||
        throw(ArgumentError("interpolation must be :linear or :nearest"))
    m, s = reg.moving, reg.static
    size(image) == m.n ||
        throw(ArgumentError("the image must have the voxels of the moving scan, $(m.n)"))
    interpolation === :linear && return _warp(
        reg,
        image,
        m.mm,
        m.first,
        s.n,
        s.mm,
        s.first,
        outside,
        false,
    )
    f = copyto!(_new(image, Float32, size(reg.forward)), Float32.(reg.forward))
    return _warp_nearest!(
        _new(image, s.n),
        Float32,
        reg,
        f,
        image,
        m.mm,
        m.first,
        s.mm,
        s.first,
        eltype(image)(outside),
    )
end
transform_image(
    reg::AnatomyRegistration,
    image::PhysicalImage{<:Any, 5};
    kw...,
) = transform_image(reg, reshape(image.data, spatial_size(image)); kw...)

"""
    transform_labels(reg, labels; outside=0)

A label map on the voxels of the moving scan carried onto those of the static one. Every static voxel takes the label that fills most
of it, so a thick slice is not judged by its middle alone, and every value stays one of the labels.
"""
function transform_labels(
    reg::AnatomyRegistration,
    labels::AbstractArray{<:Integer, 3};
    outside = 0,
)
    m, s = reg.moving, reg.static
    size(labels) == m.n ||
        throw(ArgumentError("the labels must have the voxels of the moving scan, $(m.n)"))
    return _warp(reg, labels, m.mm, m.first, s.n, s.mm, s.first, outside, true)
end

"""
    volume_change(reg) -> (X, Y, Z) array over the nodes

How much the motion stretches the volume at each node (determinant of its derivative, the affine part apart). 1 is no change; 0 or less
means the motion folds there and cannot be trusted.
"""
function volume_change(reg::AnatomyRegistration{T}) where {T}
    n, h, f = reg.grid.n, reg.grid.mm, reg.forward
    out = ones(T, n)
    for k in 1:n[3], j in 1:n[2], i in 1:n[1]
        slope(c, d) = begin
            a = ntuple(e -> e == d ? max((i, j, k)[e] - 1, 1) : (i, j, k)[e], 3)
            b = ntuple(e -> e == d ? min((i, j, k)[e] + 1, n[e]) : (i, j, k)[e], 3)
            (f[c, b...] - f[c, a...]) / ((b[d] - a[d]) * h[d]) + (c == d)
        end
        J = ntuple(e -> slope((e - 1) % 3 + 1, (e - 1) ÷ 3 + 1), 9)
        out[i, j, k] = J[1] * (J[5] * J[9] - J[6] * J[8]) -
            J[4] * (J[2] * J[9] - J[3] * J[8]) +
            J[7] * (J[2] * J[6] - J[3] * J[5])
    end
    return out
end

# ============================================================================
# The fit
# ============================================================================

"""
    register_anatomy(moving, static; moving_labels, static_labels, structures, around, ...) -> AnatomyRegistration

Register two CT scans of one body, whatever contrast each has. `moving` and `static` are 3D [`PhysicalImage`](@ref)s in HU
(one channel, one batch); spacing and origin in mm are used throughout.

Two ways to use it:
- **with label maps**: `moving_labels` and `static_labels`, (X, Y, Z) integer arrays on the voxels of the scans. Every label in
  `structures` pulls on its counterpart, and the start comes from their centres.
- **by the images alone**: leave the label maps out.

# Keyword arguments
- `window=(-150, 60)`: HU range that counts. Its top lies near the brightness of blood and muscle without contrast. The scans themselves
  are never changed.
- `around=nothing`: points (3 x n, mm, in the moving scan), such as artery centre lines: what lies within `around_mm` of them
  weighs up to `around_weight` + 1 times more. It helped when the heart had moved by 15 mm and hurt below that, so it is off by default.
- `levels_mm`, `iterations`, `smooth_mm`: voxel size, most iterations and smoothness of the motion at each level, coarse to fine:
  `(4, 2, 1)`, `(60, 60, 30)`, `(10, 7, 5)` with label maps, and one coarser level first, `(8, 4, 2, 1)`, by the images alone.
- `label_weight=(1, 0.5, 0.1)`, `image_weight`: pull of each structure and of the image, per level. Label maps lead at first; at the end
  the image does, because drawn edges are never exact.
- `node_mm=5`: spacing of the nodes the motion lives on. `roughness=0.02`: price of strain. `step_mm=0.8`: largest move per iteration.
- `every=3`: the finest level looks at one voxel in three, others at each step.
- `loss=nothing`: how the images are compared. By default the mean squared difference, inside the one fast loop over the voxels. Any
  function `loss(moved, static)` that returns one number takes its place, such as `ncc_loss` or one you write (see
  [`loss_and_gradient`](@ref)): it gets both images on the static level's grid, (X, Y, Z, 1, 1), scaled to 0..1 over `window`.
  Make it a mean over the voxels, not a sum, so that it stays in balance with the structures and with `roughness`.
- `tolerance=1e-3`: a level ends when the loss fell by less than this share over 10 iterations.
"""
function register_anatomy(
    moving::PhysicalImage{T, 5},
    static::PhysicalImage{T, 5};
    moving_labels = nothing,
    static_labels = nothing,
    structures = nothing,
    around = nothing,
    around_mm = 15,
    around_weight = 4,
    window = (-150, 60),
    levels_mm = moving_labels === nothing ? (8, 4, 2, 1) : (4, 2, 1),
    iterations = moving_labels === nothing ? (80, 60, 60, 30) : (60, 60, 30),
    smooth_mm = moving_labels === nothing ? (16, 10, 7, 5) : (10, 7, 5),
    label_weight = moving_labels === nothing ? map(_ -> 0, levels_mm) : (1, 0.5, 0.1),
    image_weight = map(_ -> 1, levels_mm),
    node_mm = 5,
    squarings::Int = 6,
    affine_levels_mm = (6, 3),
    affine_iterations = (80, 40),
    margin_mm = 15,
    roughness = 0.02,
    step_mm = 0.8,
    floor_share = 1,
    tolerance = 1.0e-3,
    every = 3,
    loss = nothing,
    verbose::Bool = false,
) where {T}
    t0 = time()
    size(moving.data, 4) ==
        size(moving.data, 5) ==
        size(static.data, 4) ==
        size(static.data, 5) ==
        1 ||
        throw(ArgumentError("one channel and one batch"))
    (moving_labels === nothing) == (static_labels === nothing) ||
        throw(ArgumentError("give both label maps or neither"))
    masks = moving_labels !== nothing
    img_m, img_s = reshape(moving.data, spatial_size(moving)),
        reshape(static.data, spatial_size(static))
    full_m, full_s = _Grid{T}(size(img_m), moving.spacing, moving.origin),
        _Grid{T}(size(img_s), static.spacing, static.origin)
    names = Int[]
    table = nothing
    if masks
        size(moving_labels) == size(img_m) && size(static_labels) == size(img_s) ||
            throw(ArgumentError("a label map must have the voxels of its scan"))
        all(l -> minimum(l) >= 0 && maximum(l) <= 255, (moving_labels, static_labels)) ||
            throw(ArgumentError("labels must lie between 0 and 255"))
        names = structures === nothing ?
            _shared_labels(moving_labels, static_labels) :
            collect(Int, structures)
        isempty(names) && throw(ArgumentError("the label maps share no structure"))
        host = zeros(UInt8, 256)
        for (c, l) in enumerate(names)
            host[l + 1] = c + 1
        end
        table = _new(img_m, UInt8, 256)
        copyto!(table, host)
    end
    return _register_anatomy(
        img_m,
        img_s,
        moving_labels,
        static_labels,
        table,
        Val(length(names) + 1),
        full_m,
        full_s,
        t0;
        around,
        around_mm,
        around_weight,
        window,
        levels_mm,
        iterations,
        node_mm,
        smooth_mm,
        squarings,
        label_weight,
        image_weight,
        affine_levels_mm,
        affine_iterations,
        margin_mm,
        roughness,
        step_mm,
        floor_share,
        tolerance,
        every,
        loss,
        verbose,
    )
end

# scans of different number types
_single(p::PhysicalImage) = PhysicalImage(
    Float32.(p.data);
    spacing = p.spacing,
    origin = p.origin,
)
register_anatomy(
    moving::PhysicalImage{<:Any, 5},
    static::PhysicalImage{<:Any, 5};
    kw...,
) = register_anatomy(_single(moving), _single(static); kw...)

function _label_counts(l)
    counts = zeros(Int, 256)
    for v in Array(l)
        counts[Int(v) + 1] += 1
    end
    return counts
end
function _shared_labels(a, b)
    p, q = _label_counts(a), _label_counts(b)
    return [l for l in 1:255 if p[l + 1] >= 50 && q[l + 1] >= 50]
end

# centre and volume of every structure from a coarse level (C, X, Y, Z)
function _centres(L, g::_Grid)
    a = Array(L)
    C = size(a, 1)
    s = zeros(4, C)
    for k in axes(a, 4), j in axes(a, 3), i in axes(a, 2), c in 2:C
        w = Float64(a[c, i, j, k])
        s[1, c] += w * (g.first[1] + (i - 1) * g.mm[1])
        s[2, c] += w * (g.first[2] + (j - 1) * g.mm[2])
        s[3, c] += w * (g.first[3] + (k - 1) * g.mm[3])
        s[4, c] += w
    end
    return s[1:3, 2:C] ./ max.(s[4:4, 2:C], 1.0e-6), s[4, 2:C]
end

function _register_anatomy(
    img_m,
    img_s,
    lab_m,
    lab_s,
    table,
    vc::Val{C},
    full_m::_Grid{T},
    full_s::_Grid{T},
    t0;
    around,
    around_mm,
    around_weight,
    window,
    levels_mm,
    iterations,
    node_mm,
    smooth_mm,
    squarings,
    label_weight,
    image_weight,
    affine_levels_mm,
    affine_iterations,
    margin_mm,
    roughness,
    step_mm,
    floor_share,
    tolerance,
    every,
    loss,
    verbose,
) where {T, C}
    masks = C > 1
    seconds = Dict{Symbol, Float64}()
    weights(l, i) = ntuple(c -> c == 1 ? T(i) : T(l), Val(C))
    level(img, lab, g, to) = _level(img, lab, table, vc, g, to, window)
    sweep!(args...; slope = true, kw...) = loss === nothing ?
        _sweep!(args...; kw...) :
        _sweep_by!(loss, args...; slope)

    # ---- start: the centres of the structures, or the scanner's own coordinates
    mm = first(affine_levels_mm)
    gs = _grid(full_s.first, _last(full_s), mm, T)
    gm = _grid(full_m.first, _last(full_m), mm, T)
    S, M = level(img_s, lab_s, full_s, gs), level(img_m, lab_m, full_m, gm)
    A = Matrix{Float64}([1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1])
    box = (gs.first, _last(gs))
    if masks
        ps, vs = _centres(S, gs)
        pm, vm = _centres(M, gm)
        w = sqrt.(min.(vs, vm))
        w ./= sum(w)
        A[1:3, 4] = pm * w - ps * w
        a = Array(S)
        inside = findall(>(0.3), dropdims(sum(@view(a[2:C, :, :, :]); dims = 1); dims = 1))
        lo, hi = Tuple(minimum(inside)), Tuple(maximum(inside))
        box = (
            T.(max.(full_s.first, gs.first .+ (lo .- 1) .* gs.mm .- margin_mm)),
            T.(min.(_last(full_s), gs.first .+ (hi .- 1) .* gs.mm .+ margin_mm)),
        )
    end

    if !masks &&
            any(max.(full_s.first, full_m.first) .>= min.(_last(full_s), _last(full_m)))
        @warn "The two scans do not overlap in mm, so the middles of the scans are the start. Check `spacing` and `origin`."
        A[1:3, 4] .= ((full_m.first .+ _last(full_m)) .- (full_s.first .+ _last(full_s))) ./
            2
    end

    # ---- the nodes, over the box and a little more
    pad = T(node_mm)
    gu = _grid(box[1] .- pad, box[2] .+ pad, node_mm, T)
    zero_nodes() = fill!(_new(img_m, T, 3, gu.n...), zero(T))
    force, tmp, v, x = zero_nodes(), zero_nodes(), zero_nodes(), zero_nodes()
    buffer = fill!(_new(img_m, T, length(force) + 512), zero(T))
    own, own_nodes = _own(buffer), _own(force)

    # ---- affine: a linear motion is exact on the nodes, so the same loop gives its force
    centre = collect(Float64, (box[1] .+ box[2]) ./ 2)
    nodes = [
        d == 4 ? 1.0 : Float64(gu.first[d] + (Tuple(c)[d] - 1) * gu.mm[d]) - centre[d]
        for d in 1:4, c in vec(CartesianIndices(gu.n))
    ]
    P = [A[1:3, 1:3] (A[1:3, 1:3] * centre + A[1:3, 4])] # z = P * [x - centre; 1]
    pace = [fill(0.02, 3, 3) fill(1.0, 3)] # 1 mm at the centre, and 1 mm at 50 mm from it
    fill!(v, zero(T))
    losses = Vector{Float64}[]
    full(P) = [P[:, 1:3] (P[:, 4] - P[:, 1:3] * centre); 0 0 0 1]
    if !masks
        P = _best_shift(
            sweep!,
            P,
            full,
            force,
            buffer,
            own,
            S,
            M,
            v,
            gs,
            gm,
            gu,
            weights(0, 1),
        )
    end
    for (l, (mm, its)) in enumerate(zip(affine_levels_mm, affine_iterations))
        gs = _grid(box[1], box[2], mm, T)
        S = level(img_s, lab_s, full_s, gs)
        if l > 1
            gm = _grid(full_m.first, _last(full_m), mm, T)
            M = level(img_m, lab_m, full_m, gm)
        end
        m1, m2 = zeros(3, 4), zeros(3, 4)
        history = Float64[]
        for it in 1:its
            A = full(P)
            value, _ = sweep!(
                force,
                buffer,
                own,
                S,
                M,
                v,
                gs,
                gm,
                gu,
                A,
                weights(label_weight[1], image_weight[1]),
                nothing,
            )
            push!(history, value)
            # the force is on x before A, in nodes: bring it to moving mm, then onto the 12 numbers
            g = (A[1:3, 1:3]' \ reshape(Float64.(Array(force)), 3, :) ./ gu.mm[1]) * nodes'
            g .*= pace
            m1 .= 0.8 .* m1 .+ 0.2 .* g
            m2 .= 0.95 .* m2 .+ 0.05 .* g.^2
            rate = (l == 1 ? 1.0 : 0.3) * (1 + cospi(it / its)) / 2
            P .-= rate .*
                pace .*
                (m1 ./ (1 - 0.8^it)) ./
                (sqrt.(m2 ./ (1 - 0.95^it)) .+ 1.0e-12)
            _flat(history, tolerance) && break
        end
        push!(losses, history)
    end
    A = full(P)
    seconds[:affine] = time() - t0
    verbose &&
        println(
            "affine: ",
            round(seconds[:affine], digits = 2),
            " s, loss ",
            round(last(last(losses)), digits = 5),
        )

    # ---- the motion of the heart
    m, s = zero_nodes(), zero_nodes()
    stages = [zero_nodes() for _ in 0:squarings]
    for (l, (mm, its)) in enumerate(zip(levels_mm, iterations))
        gs = _grid(box[1], box[2], mm, T)
        gm = _grid(full_m.first, _last(full_m), mm, T)
        S, M = level(img_s, lab_s, full_s, gs), level(img_m, lab_m, full_m, gm)
        w = weights(label_weight[l], image_weight[l])
        focus = around === nothing ?
            nothing :
            _focus(around, A, stages[end], gu, around_mm, around_weight)
        sigma = smooth_mm[l] / node_mm
        r = max(1, ceil(Int, 2.5sigma))
        host = T[exp(-o^2 / (2sigma^2)) for o in -r:r]
        kernel = _new(img_m, T, length(host))
        copyto!(kernel, host ./ sum(host))
        l > 1 && (fill!(m, zero(T)); fill!(s, zero(T)))
        history = Float64[]
        for it in 1:its
            _smooth_nodes!(v, tmp, x, gu.n, kernel, r)
            u = _exponential!(stages, v, gu.n, 1)
            value, _ = sweep!(
                force,
                buffer,
                own,
                S,
                M,
                u,
                gs,
                gm,
                gu,
                A,
                w,
                focus;
                every = l == length(levels_mm) ? every : 1,
                start = 17it,
            )
            push!(history, value)
            _∇exponential!(force, tmp, own_nodes, stages, gu.n, 1)
            _roughness!(force, v, gu.n, roughness)
            _smooth_nodes!(stages[1], tmp, force, gu.n, kernel, r)
            _adam_nodes!(
                x,
                stages[1],
                m,
                s,
                it,
                step_mm / node_mm * (0.1 + 0.9 * (1 + cospi(it / its)) / 2),
                floor_share,
            )
            _flat(history, tolerance) && break
        end
        _smooth_nodes!(v, tmp, x, gu.n, kernel, r)
        _exponential!(stages, v, gu.n, 1)
        push!(losses, history)
        verbose &&
            println(
                "level ",
                mm,
                " mm: ",
                length(history),
                " iterations, loss ",
                round(first(history), digits = 5),
                " -> ",
                round(last(history), digits = 5),
            )
    end
    forward = Array(stages[end]) .* T(node_mm)
    inverse = Array(_exponential!(stages, v, gu.n, -1)) .* T(node_mm)
    seconds[:motion] = time() - t0 - seconds[:affine]
    return AnatomyRegistration{T}(
        A,
        gu,
        Array(v),
        forward,
        inverse,
        losses,
        seconds,
        full_m,
        full_s,
    )
end

"The loss fell by less than the share `tolerance` over the last 10 iterations."
_flat(h, tolerance) = length(h) > 20 &&
    h[end - 10] - minimum(@view h[end - 9:end]) < tolerance * h[end - 10]

"The best start among shifts up to 30 mm, 10 mm apart, by the coarse images."
function _best_shift(sweep!, P, full, force, buffer, own, S, M, v, gs, gm, gu, w)
    best, bestP = Inf, P
    for dz in -30:10:30, dy in -20:10:20, dx in -20:10:20
        Q = copy(P)
        Q[:, 4] .+= (dx, dy, dz)
        value, share = sweep!(
            force,
            buffer,
            own,
            S,
            M,
            v,
            gs,
            gm,
            gu,
            full(Q),
            w,
            nothing;
            slope = false,
        )
        share > 0.4 || continue
        value < best && ((best, bestP) = (value, Q))
    end
    return bestP
end

"Weight on the nodes: 1 far away, rising to 1 + `more` at the points as carried so far."
function _focus(points, A, u, gu::_Grid{T}, reach, more) where {T}
    host = zeros(T, gu.n)
    f = Array(u) .* gu.mm[1]
    Ai = inv(A)
    r = ceil(Int, reach / gu.mm[1])
    seen = Set{NTuple{3, Int}}()
    for i in axes(points, 2)
        z = Ai[1:3, 1:3] * points[:, i] .+ Ai[1:3, 4]
        p = z
        for _ in 1:10
            p = z .- _displaced(f, gu, p)
        end
        at = round.(Int, (Tuple(p) .- gu.first) ./ gu.mm)
        at in seen && continue
        push!(seen, at)
        for k in max(0, at[3] - r):min(gu.n[3] - 1, at[3] + r), j in max(0, at[2] - r):min(
                    gu.n[2] - 1,
                    at[2] + r,
                ), i in max(0, at[1] - r):min(gu.n[1] - 1, at[1] + r)
            d = sqrt(T((i - at[1])^2 + (j - at[2])^2 + (k - at[3])^2)) * gu.mm[1] / T(reach)
            d < 1 && (host[i + 1, j + 1, k + 1] = max(host[i + 1, j + 1, k + 1], 1 - d))
        end
    end
    out = _new(u, T, gu.n)
    copyto!(out, one(T) .+ T(more) .* host)
    return out
end
