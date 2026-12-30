# Every loop of the package goes through `_each`, and every sum through `_total`. On a GPU both carry an Enzyme rule, so that
# Enzyme differentiates the plain body of a loop inside a kernel of its own and never has to look at the code that launches it.
# On the CPU Enzyme goes through the threads by itself.

"f(i) for i in 1:n on the device of `like`, which must hold at least n numbers."
_each(f::F, n::Int, like::AbstractArray) where {F} = _launch(
    _Body{F}(),
    _others(f),
    _numbers(f),
    n,
    like,
)
function _each(f::F, n::Int, ::Array) where {F}
    parts = min(Threads.nthreads(), n)
    if parts <= 1
        for i in 1:n
            f(i)
        end
    else
        Threads.@threads for t in 1:parts
            for i in (((t - 1) * n) ÷ parts + 1):((t * n) ÷ parts)
                f(i)
            end
        end
    end
    return nothing
end
_each(f::F, a::AbstractArray) where {F} = _each(f, length(a), a)

# A loop body is a closure. Enzyme follows the arrays in it through their shadows, but a number that depends on the images has no
# place in a GPU kernel to put its derivative. So the numbers a body captured travel beside it, and are put back inside the kernel.
abstract type _Loop end
struct _Body{F} <: _Loop end
@generated _numbers(f::F) where {F} = Expr(
    :tuple,
    (:(getfield(f, $i)) for i in 1:fieldcount(F) if fieldtype(F, i) <: AbstractFloat)...
)
@generated _others(f::F) where {F} = Expr(
    :tuple,
    (:(getfield(f, $i)) for i in 1:fieldcount(F) if !(fieldtype(F, i) <: AbstractFloat))...
)
@inline (::_Body{F})(i, others, numbers) where {F} = (
    _whole(_Body{F}(), others, numbers)(i);
    nothing
)
@generated function _whole(::_Body{F}, others::Tuple, numbers::Tuple) where {F}
    fieldcount(F) == 0 && return Expr(:new, F)
    a, b, values, types = 0, 0, [], []
    for i in 1:fieldcount(F)
        if fieldtype(F, i) <: AbstractFloat
            push!(values, :(numbers[$(b += 1)]))
            push!(types, fieldtype(numbers, b))
        else
            push!(values, :(others[$(a += 1)]))
            push!(types, fieldtype(others, a))
        end
    end
    # the last type parameters of a closure are the types of what it captured, in order
    fixed = F.parameters[1:length(F.parameters) - length(types)]
    return Expr(:new, F.name.wrapper{fixed..., types...}, values...)
end

# The four things a loop needs from a GPU. Enzyme reads all code it can reach, even below a function that has a rule, and below
# these lies the whole launching code of the GPU package: a minute of compiling. The dynamic call keeps it out of sight.
@inline _hidden(f, args...) = Base.inferencebarrier(f)(args...)
@noinline _launch(
    body::_Loop,
    others::Tuple,
    numbers::Tuple,
    n::Int,
    like::AbstractArray,
) = (_hidden(_launch_now, body, others, numbers, n, like); nothing)
_launch_now(body::B, others, numbers, n, like) where {B} = AK.foreachindex(
    i -> body(i, others, numbers),
    view(like, 1:n),
)

"An array like `a`, with nothing in it yet."
_new(a::AbstractArray{T}) where {T} = _make(a, T, size(a))
_new(a::AbstractArray{T}, dims::Int...) where {T} = _make(a, T, dims)
_new(a::AbstractArray{T}, dims::Dims) where {T} = _make(a, T, dims)
_new(a::AbstractArray, ::Type{T}) where {T} = _make(a, T, size(a))
_new(a::AbstractArray, ::Type{T}, dims::Int...) where {T} = _make(a, T, dims)
_new(a::AbstractArray, ::Type{T}, dims::Dims) where {T} = _make(a, T, dims)
_make(a::Array, ::Type{T}, dims::Dims{N}) where {T, N} = Array{T, N}(undef, dims)
_make(a::AbstractArray, ::Type{T}, dims::Dims) where {T} = _allocated(a, T, dims)
@noinline _allocated(a::A, ::Type{T}, dims::Dims{N}) where {A <:
    AbstractArray, T, N} = _hidden(similar, a, T, dims)::Core.Compiler.return_type(
    similar,
    Tuple{A, Type{T}, Dims{N}},
)

"The sum of an array, as a number."
_total(a::Array{T}) where {T} = sum(a)
_total(a::AbstractArray) = _reduced(a)
@noinline _reduced(a::AbstractArray{T}) where {T} = _hidden(_sum_now, a)::T
_sum_now(a::AbstractArray{T}) where {T} = AK.reduce(+, a; init = zero(T))

"One number as an array of one element on the device of `like`: what the losses return."
_boxed(x::T, like::Array) where {T} = T[x]
_boxed(x::T, like::AbstractArray) where {T} = _on_device(x, like)
@noinline _on_device(x::T, like::AbstractArray) where {T} = (
    a = _allocated(like, T, (1,));
    _hidden(fill!, a, x);
    a
)

# Many voxels that add to few numbers queue for them on a GPU: give every number 256 places, and add those up at the end.
_places(a::AbstractArray{T}) where {T} = fill!(_new(a, (size(a)..., 256)), zero(T))
function _add_places!(a::AbstractArray{T}, places) where {T}
    n = length(a)
    _each(a) do i
        x = zero(T)
        for p in 0:255
            x += @inbounds places[i + n * p]
        end
        @inbounds a[i] += x
    end
    return a
end

# ============================================================================
# The Enzyme rules
# ============================================================================

const _Reverse = EnzymeRules.RevConfigWidth{1}

# arrays that are written again before the way back are kept as they were; one whose shadow is itself is a constant and stays
_keep(a::AbstractArray, d) = a === d ? a : copy(a)
_keep(a, d) = a

@noinline function EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_launch)},
    ::Type{<:Annotation},
    body::Const,
    others::Annotation,
    numbers::Annotation,
    n::Const,
    like::Annotation,
)
    kept = others isa Duplicated && EnzymeRules.overwritten(config)[3] ?
        map(_keep, others.val, others.dval) :
        nothing
    _launch(body.val, others.val, numbers.val, n.val, like.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, kept)
end
@noinline function EnzymeRules.reverse(
    config::_Reverse,
    ::Const{typeof(_launch)},
    ::Type{<:Annotation},
    kept,
    body::Const,
    others::Annotation,
    numbers::Annotation,
    n::Const,
    like::Annotation,
)
    back = numbers isa Active ? map(zero, numbers.val) : nothing
    if others isa Duplicated
        mode, a = EnzymeRules.set_config(Reverse, config),
            kept === nothing ? others.val : kept
        if numbers isa Active && !isempty(numbers.val)
            # 256 places per number, so that not every voxel adds to the same one
            x = map(v -> fill!(similar(like.val, typeof(v), 256), v), numbers.val)
            dx = map(v -> fill!(similar(v), zero(eltype(v))), x)
            _launch_back(mode, body.val, a, others.dval, x, dx, n.val, like.val)
            back = map(_reduced, dx)
        else
            _launch_back(mode, body.val, a, others.dval, numbers.val, n.val, like.val)
        end
    end
    return (nothing, nothing, back, nothing, nothing)
end
_launch_back(mode::M, body::B, a, da, numbers, n, like) where {M, B} = AK.foreachindex(view(
    like,
    1:n,
)) do i
    Enzyme.autodiff_deferred(
        mode,
        Const(body),
        Const,
        Const(i),
        Duplicated(a, da),
        Const(numbers),
    )
    nothing
end
_launch_back(mode::M, body::B, a, da, x, dx, n, like) where {M, B} = AK.foreachindex(view(
    like,
    1:n,
)) do i
    Enzyme.autodiff_deferred(
        mode,
        Const(_with_places),
        Const,
        Const(body),
        Const(i),
        Duplicated(a, da),
        Duplicated(x, dx),
    )
    nothing
end
@inline _with_places(body, i, others, x) = body(
    i,
    others,
    map(v -> @inbounds(v[i % 256 + 1]), x),
)

@noinline function EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_allocated)},
    ::Type{<:Annotation},
    a::Annotation,
    ::Const{Type{T}},
    dims::Annotation,
) where {T}
    out = _allocated(a.val, T, dims.val)
    shadow = EnzymeRules.needs_shadow(config) ?
        fill!(similar(out), zero(eltype(out))) :
        nothing
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? out : nothing,
        shadow,
        nothing,
    )
end
@noinline EnzymeRules.reverse(
    ::_Reverse,
    ::Const{typeof(_allocated)},
    ::Type{<:Annotation},
    tape,
    a::Annotation,
    ::Const,
    dims::Annotation,
) = (nothing, nothing, dims isa Active ? map(zero, dims.val) : nothing)

@noinline function EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_reduced)},
    ::Type{<:Annotation},
    a::Annotation,
)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? _reduced(a.val) : nothing,
        nothing,
        nothing,
    )
end
@noinline function EnzymeRules.reverse(
    config::_Reverse,
    ::Const{typeof(_reduced)},
    back,
    tape,
    a::Annotation,
)
    back isa Active && a isa Duplicated && a.dval !== a.val && (a.dval .+= back.val)
    return (nothing,)
end

@noinline function EnzymeRules.augmented_primal(
    config::_Reverse,
    ::Const{typeof(_on_device)},
    ::Type{<:Annotation},
    x::Annotation,
    like::Annotation,
)
    out = _on_device(x.val, like.val)
    shadow = EnzymeRules.needs_shadow(config) ?
        fill!(similar(out), zero(eltype(out))) :
        nothing
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? out : nothing,
        shadow,
        shadow,
    )
end
@noinline function EnzymeRules.reverse(
    ::_Reverse,
    ::Const{typeof(_on_device)},
    ::Type{<:Annotation},
    shadow,
    x::Annotation,
    like::Annotation,
)
    dx = x isa Active ? (shadow === nothing ? zero(x.val) : _reduced(shadow)) : nothing
    shadow === nothing || fill!(shadow, zero(eltype(shadow)))
    return (dx, nothing)
end
