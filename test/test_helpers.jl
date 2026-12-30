# Test helpers - Metal availability checking and conditional GPU arrays

using Test

# Guard against multiple includes
if !@isdefined(METAL_AVAILABLE)
    # Check Metal availability at load time
    const METAL_AVAILABLE = try
        using Metal
        Metal.functional()
    catch
        false
    end

    if METAL_AVAILABLE
        @info "Metal GPU available - running GPU tests"
    else
        @info "Metal GPU not available - GPU tests will be skipped"
    end

    # Helper to create GPU array if Metal is available, otherwise return CPU array
    function maybe_gpu(arr::AbstractArray)
        if METAL_AVAILABLE
            return MtlArray(arr)
        else
            return arr
        end
    end

    # Helper to create zeros on GPU if available
    function maybe_gpu_zeros(T::Type, dims...)
        if METAL_AVAILABLE
            return Metal.zeros(T, dims...)
        else
            return zeros(T, dims...)
        end
    end

    # Macro to conditionally run GPU tests
    macro gpu_testset(name, body)
        quote
            if METAL_AVAILABLE
                @testset $(esc(name)) $(esc(body))
            else
                @testset $(esc(name)) begin
                    @info "Skipping GPU test: Metal not available"
                    @test_skip false
                end
            end
        end
    end

    # Check if array is a GPU array
    function is_gpu_array(arr)
        if METAL_AVAILABLE
            return arr isa MtlArray
        else
            return false
        end
    end

    # An array and its slope; and the value of a function together with the way back through it, by Enzyme
    using Enzyme: Enzyme
    struct Both{X, D}
        x::X
        dx::D
    end
    function _weighted(f, weight, args...)
        y = f(args...)
        product = MedicalImageRegistration._new(y)
        MedicalImageRegistration._each(
            i -> (@inbounds product[i] = y[i] * weight[i]; nothing),
            length(y),
            y,
        )
        return MedicalImageRegistration._total(product)
    end
    "The output with a slope to fill in, and `pullback()`, which adds to the slopes of the arguments."
function with_way_back(f::Both, args::Both...; kw...)
        g = isempty(kw) ? f.x : (a...) -> f.x(a...; kw...)
        y = g(map(a -> a.x, args)...)
        out = Both(y, zero(y))
        pullback() = (
            Enzyme.autodiff(
                Enzyme.set_runtime_activity(Enzyme.Reverse),
                Enzyme.Const(_weighted),
                Enzyme.Active,
                Enzyme.Const(g),
                Enzyme.Const(out.dx),
                map(
                    a -> a.dx isa AbstractArray ?
                        Enzyme.Duplicated(a.x, a.dx) :
                        Enzyme.Const(a.x),
                    args,
                )...,
            );
            nothing
        )
        return out, pullback
    end
end # if !@isdefined(METAL_AVAILABLE)
