# Gradients. Every operation is a plain function, and Enzyme differentiates it. Where a way back written by hand is faster than
# what Enzyme makes of the plain function, it stands behind an Enzyme rule here, so that a user only ever meets Enzyme.

"""
An image on the GPU as a user's loss sees it. Broadcasts and sums over it run on the GPU through the loops of this package, which
Enzyme can go back through; over the arrays of a GPU package itself it cannot, as soon as a number that depends on the images,
such as a mean, takes part.
"""
struct Voxels{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
end
_bare(a::Voxels) = a.data
_bare(a) = a

_scratch(a) = fill!(_new(a), zero(eltype(a)))
_or_scratch(d, a) = d === nothing ? _scratch(a) : d

# back!(shadows, slope of the output, arguments; keywords...) adds to the shadows; `nothing` stands for an argument without one
_back!((da, db), d, (a, b), ::typeof(mse_loss)) = _∇mse_loss!(
    _or_scratch(da, a),
    _or_scratch(db, b),
    d,
    a,
    b,
)
_back!(shadows, d, args, ::typeof(dice_score)) = _dice_back!(shadows, d, args, 1)
_back!(shadows, d, args, ::typeof(dice_loss)) = _dice_back!(shadows, d, args, -1)
function _dice_back!((da, db), d, (a, b), sign_)
    product, both = _new(a), _new(a)
    _each(a) do i
        @inbounds product[i] = a[i] * b[i]
        @inbounds both[i] = a[i] + b[i]
    end
    return _∇dice_score!(
        _or_scratch(da, a),
        _or_scratch(db, b),
        eltype(d)(sign_) .* d,
        a,
        b,
        _total(product),
        _total(both),
    )
end
function _back!(
    (da, db),
    d,
    (a, b)::Tuple{AbstractArray{T}, Any},
    ::typeof(ncc_loss);
    kernel_size::Int = 7,
    eps_num = T(1.0e-5),
    eps_denom = T(1.0e-5),
) where {T}
    return _∇ncc_loss_3d!(
        _or_scratch(da, a),
        _or_scratch(db, b),
        d,
        a,
        b,
        kernel_size,
        T(eps_num),
        T(eps_denom),
    )
end
_information_back!(::typeof(mi_loss)) = _∇mi_loss!
_information_back!(::typeof(nmi_loss)) = _∇nmi_loss!
function _back!(
    (da, db),
    d,
    (a, b)::Tuple{AbstractArray{T}, Any},
    f::Union{typeof(mi_loss), typeof(nmi_loss)};
    num_bins::Int = 64,
    sigma::Real = T(1),
    intensity_range = nothing,
) where {T}
    ga, gb = _scratch(a), _scratch(b)
    (a1, a2), (b1, b2) = intensity_range === nothing ?
        (_get_minmax(a), _get_minmax(b)) :
        (T.(intensity_range), T.(intensity_range))
    lo, hi = min(a1, b1), max(a2, b2)
    range_ = hi - lo < T(1.0e-10) ? one(T) : hi - lo
    _information_back!(f)(ga, gb, d, a, b, num_bins, T(sigma), lo, range_ / T(num_bins))
    if intensity_range === nothing && hi - lo >= T(1.0e-10)
        # the bins themselves hang on the darkest and the brightest voxel
        at = _new(a)
        _each(at) do i
            @inbounds at[i] = (ga[i] * (a[i] - lo) + gb[i] * (b[i] - lo)) / range_
        end
        to_hi = -_total(at)
        to_lo = -to_hi - _total(ga) - _total(gb)
        a1 <= b1 ? _add_at!(ga, a, lo, to_lo) : _add_at!(gb, b, lo, to_lo)
        a2 >= b2 ? _add_at!(ga, a, hi, to_hi) : _add_at!(gb, b, hi, to_hi)
    end
    da === nothing || (da .+= ga)
    db === nothing || (db .+= gb)
    return nothing
end
function _add_at!(g, a, value, x)
    i = LinearIndices(a)[findfirst(==(value), a)]
    view(g, i:i) .+= x
    return nothing
end

function _back!(
    (da, dg),
    d,
    (a, g),
    ::typeof(grid_sample);
    padding_mode::Symbol = :zeros,
    align_corners::Bool = true,
    interpolation::Symbol = :bilinear,
)
    interpolation === :nearest && return nothing # steps: no slope anywhere
    pm, ac = padding_mode === :zeros ? ZerosPadding() : BorderPadding(), Val(align_corners)
    if ndims(a) == 4
        da === nothing || _∇grid_sample_input_2d!(da, d, g, pm, ac)
        dg === nothing || _∇grid_sample_grid_2d!(dg, d, a, g, pm, ac)
    else
        da === nothing || _∇grid_sample_input_3d!(da, d, g, pm, ac)
        dg === nothing || _∇grid_sample_grid_3d!(dg, d, a, g, pm, ac)
    end
    return nothing
end
function _back!((dt, _), d, args, ::typeof(affine_grid); align_corners::Bool = true)
    dt === nothing && return nothing
    return ndims(d) == 4 ?
        _∇affine_grid_theta_2d!(dt, d, Val(align_corners)) :
        _∇affine_grid_theta_3d!(dt, d, Val(align_corners))
end
function _back!(shadows, d, args, ::typeof(compose_affine))
    s = map(_or_scratch, shadows, args)
    return size(args[1], 1) == 2 ?
        _∇compose_affine_2d!(s..., d, args...) :
        _∇compose_affine_3d!(s..., d, args...)
end
_back!(
    (dv,),
    d,
    (v,)::Tuple{AbstractArray{T}},
    ::typeof(linear_elasticity);
    mu = T(2),
    lam = T(1),
) where {T} = _∇linear_elasticity!(dv, d, v, T(mu), T(lam))
function _back!((dv, _), d, (v, sigma), ::typeof(gauss_smoothing); kernel_size = nothing)
    dv === nothing || (dv .+= _∇gauss_smoothing(d, sigma; kernel_size))
    return nothing
end

"The rules of `f`: run it and keep what is written over later; on the way back, `_back!`."
macro _rules(f)
    return esc(
        quote
            @noinline function EnzymeRules.augmented_primal(
                config::_Reverse,
                ::Const{typeof($f)},
                ::Type{RT},
                args::Vararg{Annotation, N};
                kw...,
            ) where {RT <: Annotation, N}
                kept = ntuple(
                    i -> EnzymeRules.overwritten(config)[i + 1] && args[i] isa Duplicated ?
                        _keep(_bare(args[i].val), _bare(args[i].dval)) :
                        nothing,
                    Val(N),
                )
                any(a -> a isa Active, args) &&
                    error(
                        "the gradient of ",
                        $f,
                        " is known for its images only, not for its numbers",
                    )
                out = $f(map(a -> a.val, args)...; kw...)
                shadow = EnzymeRules.needs_shadow(config) ? _scratch(out) : nothing
                return EnzymeRules.AugmentedReturn(
                    EnzymeRules.needs_primal(config) ? out : nothing,
                    shadow,
                    (shadow, kept),
                )
            end
            @noinline function EnzymeRules.reverse(
                config::_Reverse,
                ::Const{typeof($f)},
                ::Type{RT},
                (shadow, kept),
                args::Vararg{Annotation, N};
                kw...,
            ) where {RT <: Annotation, N}
                if shadow !== nothing
                    values_ = ntuple(
                        i -> kept[i] === nothing ? _bare(args[i].val) : kept[i],
                        Val(N),
                    )
                    shadows = ntuple(
                        i -> args[i] isa Duplicated &&
                            args[i].val isa AbstractArray &&
                            args[i].dval !== args[i].val ?
                            _bare(args[i].dval) :
                            nothing,
                        Val(N),
                    )
                    _back!(shadows, _bare(shadow), values_, $f; kw...)
                    fill!(_bare(shadow), zero(eltype(shadow)))
                end
                return ntuple(_ -> nothing, Val(N))
            end
        end,
    )
end
@_rules mse_loss
@_rules dice_score
@_rules dice_loss
@_rules ncc_loss
@_rules mi_loss
@_rules nmi_loss
@_rules grid_sample
@_rules affine_grid
@_rules compose_affine
@_rules linear_elasticity
@_rules gauss_smoothing

# ============================================================================
# Any loss
# ============================================================================

_scratch(v::Voxels) = Voxels(_scratch(v.data))
_seen(a::Array) = a
_seen(a::AbstractArray) = Voxels(a)
Base.size(v::Voxels) = size(v.data)
Base.IndexStyle(::Type{<:Voxels}) = IndexLinear()
Base.show(io::IO, ::MIME"text/plain", v::Voxels) = print(
    io,
    join(size(v), "×"),
    " Voxels{",
    eltype(v),
    "}",
)
Base.show(io::IO, v::Voxels) = show(io, MIME"text/plain"(), v)
Base.getindex(v::Voxels, i::Int) = _element(v.data, i)
Base.iterate(::Voxels, state...) = error(
    "a loss on the GPU works on whole images: use broadcasts (m .- s) and sums, not a loop over single voxels",
)
Base.setindex!(::Voxels, x, i...) = error("a loss must not write into the images")
Base.similar(v::Voxels, ::Type{T}, dims::Dims) where {T} = Voxels(_make(v.data, T, dims))
Base.reshape(v::Voxels, dims::Dims) = Voxels(reshape(v.data, dims))

@noinline _element(a::AbstractArray{T}, i::Int) where {T} = _hidden(_element_now, a, i)::T
_element_now(a, i) = Array(view(a, i:i))[1]
@noinline EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_element)},
    ::Type{<:Annotation},
    a::Annotation,
    i::Const,
) = EnzymeRules.AugmentedReturn(
    EnzymeRules.needs_primal(config) ? _element(a.val, i.val) : nothing,
    nothing,
    nothing,
)
@noinline function EnzymeRules.reverse(
    ::_Reverse,
    ::Const{typeof(_element)},
    back,
    tape,
    a::Annotation,
    i::Const,
)
    back isa Active &&
        a isa Duplicated &&
        a.dval !== a.val &&
        (view(a.dval, i.val:i.val) .+= back.val)
    return (nothing, nothing)
end

# broadcasts, one kernel for each function in them
struct _VoxelStyle <: Base.Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:Voxels}) = _VoxelStyle()
Base.BroadcastStyle(a::_VoxelStyle, ::Base.Broadcast.BroadcastStyle) = a
Base.broadcastable(v::Voxels) = v
Base.copy(b::Base.Broadcast.Broadcasted{_VoxelStyle}) = _mapped(b.f, map(_done, b.args)...)
Base.Broadcast.materialize!(::Voxels, ::Any) = error(
    "a loss must not write into the images",
)
_done(b::Base.Broadcast.Broadcasted) = copy(Base.Broadcast.instantiate(b))
_done(a) = a

struct _Map{F, Kinds} <:
    _Loop end # the function, and what each argument is: :image, :number or :constant
_kind(::Type{<:Voxels}) = :image
_kind(::Type{<:AbstractFloat}) = :number
_kind(::Type{<:Union{Integer, Base.RefValue, Val, Symbol, Type}}) = :constant
_kind(::Type{A}) where {A <: AbstractArray} = :image
_kind(::Type{A}) where {A} = error("a loss on the GPU cannot broadcast over a $A")
_place(a::Voxels) = a.data
_place(a::Base.RefValue) = a[]
_place(a) = a
@generated function _mapped(f::F, args::Vararg{Any, N}) where {F, N}
    kinds = map(_kind, args)
    images = [i for i in 1:N if kinds[i] === :image]
    rest = [:(_place(args[$i])) for i in 1:N if kinds[i] !== :number]
    numbers = [:(args[$i]) for i in 1:N if kinds[i] === :number]
    first_ = findfirst(a -> a <: Voxels, args)
    first_ === nothing && return :(error("a broadcast without an image"))
    # what one element gives: the function of one element of each
    one_ = [
        a <: AbstractArray ? eltype(a) : a <: Base.RefValue ? eltype(a) : a <: Type ? a : a
        for a in args
    ]
    same = [
        :(
            size(args[$i]) == size(like) ||
                error(
                    "images of different sizes in one broadcast: ",
                    size(args[$i]),
                    " and ",
                    size(like),
                )
        )
        for i in images
    ]
    whole = F <: Type ? :(()) : :(_others(f))
    own = F <: Type ? :(()) : :(_numbers(f))
    return quote
        like = args[$first_].data
        $(same...)
        out = _new(like, Core.Compiler.return_type(f, Tuple{$(one_...)}))
        _launch(
            _Map{F, $(QuoteNode(kinds))}(),
            (out, $whole, $(rest...)),
            ($own..., $(numbers...)),
            length(like),
            like,
        )
        return Voxels(out)
    end
end
@inline @generated function (::_Map{F, Kinds})(i, others, numbers) where {F, Kinds}
    mine = F <: Type ? 0 : count(k -> fieldtype(F, k) <: AbstractFloat, 1:fieldcount(F))
    f = F <: Type ?
        F.parameters[1] :
        :(
            _whole(
                _Body{F}(),
                others[2],
                $(Expr(:tuple, (:(numbers[$k]) for k in 1:mine)...)),
            )
        )
    a, b, call = 2, mine, []
    for k in Kinds
        push!(
            call,
            k === :number ?
                :(numbers[$(b += 1)]) :
                k === :image ? :(@inbounds others[$(a += 1)][i]) : :(others[$(a += 1)]),
        )
    end
    return :(@inbounds others[1][i] = $f($(call...)); nothing)
end

# sums, and the largest and smallest voxel
_whole_image(dims) = dims === Colon() ||
    error("a loss on the GPU can sum over a whole image only, not along `dims`")
Base.sum(v::Voxels; dims = :, kw...) = (_whole_image(dims); _reduced(v.data))
Base.sum(f, v::Voxels; dims = :, kw...) = (_whole_image(dims); _reduced(_mapped(f, v).data))
function Base.mapreduce(f, op, v::Voxels, more::Voxels...; dims = :, kw...)
    _whole_image(dims)
    op === (+) ||
        op === Base.add_sum ||
        op === max ||
        op === min ||
        error("a loss on the GPU can reduce by +, max or min, not by $op")
    a = f === identity ? v.data : _mapped(f, v, more...).data
    return op === max || op === min ? _extreme(op, a) : _reduced(a)
end
Base.reduce(op, v::Voxels; kw...) = mapreduce(identity, op, v; kw...)
Base.maximum(v::Voxels; dims = :, kw...) = (_whole_image(dims); _extreme(max, v.data))
Base.minimum(v::Voxels; dims = :, kw...) = (_whole_image(dims); _extreme(min, v.data))
Base.maximum(f, v::Voxels; kw...) = maximum(_mapped(f, v); kw...)
Base.minimum(f, v::Voxels; kw...) = minimum(_mapped(f, v); kw...)
Base.extrema(v::Voxels; kw...) = (minimum(v; kw...), maximum(v; kw...))
@noinline _extreme(op, a::AbstractArray{T}) where {T} = _hidden(_extreme_now, op, a)::T
_extreme_now(op, a::AbstractArray{T}) where {T} = AK.reduce(
    op,
    a;
    init = op === max ? typemin(T) : typemax(T),
)
@noinline function EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_extreme)},
    ::Type{<:Annotation},
    op::Const,
    a::Annotation,
)
    x = _extreme(op.val, a.val)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? x : nothing,
        nothing,
        LinearIndices(a.val)[findfirst(==(x), a.val)],
    )
end
@noinline function EnzymeRules.reverse(
    ::_Reverse,
    ::Const{typeof(_extreme)},
    back,
    at,
    op::Const,
    a::Annotation,
)
    back isa Active &&
        a isa Duplicated &&
        a.dval !== a.val &&
        (view(a.dval, at:at) .+= back.val)
    return (nothing, nothing)
end

# the losses and operations of the package take part in a user's loss
for f in (:mse_loss, :dice_score, :dice_loss, :ncc_loss, :mi_loss, :nmi_loss)
    @eval $f(a::Voxels{T}, b::Voxels{T}; kw...) where {T} = Voxels($f(
        a.data,
        b.data;
        kw...,
    ))
end
gauss_smoothing(a::Voxels{T, 5}, sigma::T) where {T} = Voxels(gauss_smoothing(
    a.data,
    sigma,
))

_number(x::Real) = x
_number(a::Array) = length(a) == 1 ?
    a[1] :
    error("a loss must return one number, not an array of size $(size(a))")
_number(a::AbstractArray) = length(a) == 1 ?
    _reduced(_bare(a)) :
    error("a loss must return one number, not an array of size $(size(a))")
_called(loss::L, m, s) where {L} = _number(loss(_seen(m), _seen(s)))

"""
    loss_and_gradient(loss, moved, static) -> (value, gradient)

The value of any `loss(moved, static)` and its gradient with respect to `moved`, by Enzyme. `loss` is a plain function that returns
one number: write it with broadcasts and sums, such as `(m, s) -> sum(abs2, m .- s) / length(m)`, or with the losses of this
package, and use the same function for arrays on the CPU and on the GPU. No rule has to be written. What cannot be differentiated
stops with an error.
"""
function loss_and_gradient(
    loss::L,
    moved::AbstractArray{T},
    static::AbstractArray{T},
) where {L, T}
    d = _scratch(moved)
    value = _pull!(loss, d, nothing, moved, static)
    return value, d
end

# value of the loss; its slopes are added to `dm` and `ds` (`nothing`: not wanted)
function _pull!(loss::L, dm, ds, moved, static) where {L}
    s = ds === nothing ? Const(static) : Duplicated(static, ds)
    _, value = Enzyme.autodiff(
        Enzyme.set_runtime_activity(ReverseWithPrimal),
        Const(_called),
        Active,
        Const(loss),
        Duplicated(moved, dm),
        s,
    )
    return value
end
function _pull!(
    loss::Union{
        typeof(mse_loss),
        typeof(dice_loss),
        typeof(ncc_loss),
        typeof(mi_loss),
        typeof(nmi_loss),
    },
    dm,
    ds,
    moved,
    static,
)
    out = loss(moved, static)
    _back!(
        (dm, ds),
        fill!(_new(out), one(eltype(out))),
        (moved, static),
        loss,
    ) # known: no need to wake Enzyme
    return _total(out)
end
