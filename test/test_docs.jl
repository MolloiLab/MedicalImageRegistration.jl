# The example and the guide run as printed, and the guide names only what the package exports.
using MedicalImageRegistration, Test

const ROOT = dirname(@__DIR__)

"The text of a page. Git writes other line ends on Windows."
text(page) = replace(read(page, String), "\r\n" => "\n")

"All Julia blocks of a page, one after the other, in a module of their own."
function run_page(page)
    blocks = [m[1] for m in eachmatch(r"^```julia\n(.*?)^```"ms, text(page))]
    room = Module()
    for (i, block) in enumerate(blocks)
        Base.include_string(room, block, "$(basename(page)), block $i")
    end
    return room
end

@testset "Documentation" begin
    @testset "examples/heart.jl" begin
        room = Module()
        Base.include(room, joinpath(ROOT, "examples", "heart.jl"))
        at(name) = Base.invokelatest(getglobal, room, name)
        @test Base.invokelatest(at(:dice), at(:carried), at(:true_wall)) > 0.9
        @test at(:by_region) ≈ 3
        @test issubset(Set(at(:values)), Set(at(:static).data))
    end
    @testset "docs/guide.md" begin
        room = run_page(joinpath(ROOT, "docs", "guide.md"))
        at(name) = Base.invokelatest(getglobal, room, name)
        @test issubset(Set(at(:moved)), Set(at(:moving)))
        @test at(:even).spacing == (2, 2, 2)
        last_part = split(
            read(joinpath(ROOT, "docs", "guide.md"), String),
            "## Everything else",
        )[2]
        names_ = [Symbol(m[1]) for m in eachmatch(r"`([a-z_]+)`", last_part)]
        @test all(n -> n === :inv || n in names(MedicalImageRegistration), names_)
    end
end
