# Fatou for the Julia it cannot see as code: the ```julia blocks of README.md and docs/, the examples in the docstrings of
# src/, and the cells of the Pluto notebook. Needs only Julia and `fatou`.
#
#     julia docs/fatou.jl            # check: exit 1 if a block is not formatted, cannot be read, or has a lint finding
#     julia docs/fatou.jl --write    # format in place

const ROOT = dirname(@__DIR__)
const FENCE = r"^```julia[ \t]*\n(.*?)^```[ \t]*$"ms
# one notebook cell: marker, Pluto's own notes, code, and the blank line before the next marker
const CELL = r"^# ╔═╡ (?!Cell order)([0-9a-f-]{36})\n((?:# ╠═╡ .*\n)*)(.*?)(?=\n+# ╔═╡ )"ms
# what a block cannot know: names from the text around it, and results shown but not used
const NOT_IN_BLOCKS = ["undefined-name", "unused-binding", "unused-import"]

function fatou(args, code)
    out, err = IOBuffer(), IOBuffer()
    command = Cmd(`fatou $args`; dir = ROOT, ignorestatus = true)
    done = run(pipeline(command; stdin = IOBuffer(code), stdout = out, stderr = err))
    return success(done), String(take!(out)), String(take!(err))
end

const BLOCKS = Pair{String, String}[] # label => code, linted together at the end

function piece(code, label, problems)
    isempty(strip(code)) && return code
    ok, new, message = fatou(["format", "-"], rstrip(code) * "\n")
    if !ok
        push!(problems, "$label cannot be read: $message")
        return code
    end
    new = rstrip(new)
    new == rstrip(code) || push!(problems, "$label is not formatted; it should be\n$new")
    push!(BLOCKS, label => new)
    return new
end

"Lint finds in the blocks, each under its own label. `fatou lint` reads files only."
function lint_blocks()
    return mktempdir() do folder
        config = joinpath(folder, "fatou.toml")
        write(config, "[lint]\nignore = $(repr(NOT_IN_BLOCKS))\n")
        for (i, (_, code)) in enumerate(BLOCKS)
            write(joinpath(folder, "block$i.jl"), code * "\n")
        end
        command = ["lint", "--config", config, "--output", "concise", folder]
        _, out, err = fatou(command, "")
        lines = filter(contains(r"block\d+\.jl:"), split(out * err, '\n'))
        return [
            replace(
                l,
                r"^.*block(\d+)\.jl" =>
                    m -> BLOCKS[parse(Int, match(r"block(\d+)\.jl", m)[1])][1],
            )
            for l in lines
        ]
    end
end

function page(path, write_it)
    text = read(path, String)
    name = relpath(path, ROOT)
    problems = String[]
    new = if startswith(text, "### A Pluto.jl notebook ###")
        replace(
            text,
            CELL =>
                s -> begin
                    m = match(CELL, s * "\n\n# ╔═╡ ")
                    skip = startswith(m[1], "00000000") || occursin("disabled = true", m[2])
                    code = skip ? m[3] : piece(m[3], "$name, cell $(m[1])", problems)
                    "# ╔═╡ $(m[1])\n$(m[2])$code"
                end,
        )
    else
        replace(
            text,
            FENCE =>
                s -> begin
                    code = match(FENCE, s)[1]
                    label = "$name, block `$(first(split(strip(code), '\n')))`"
                    "```julia\n$(rstrip(piece(code, label, problems)))\n```"
                end,
        )
    end
    write_it && new != text && write(path, new)
    return problems
end

function main(write_it)
    pages = [joinpath(ROOT, "README.md"), joinpath(ROOT, "examples", "cardiac_ct.jl")]
    for folder in ("docs", "src"), file in readdir(joinpath(ROOT, folder); join = true)
        endswith(file, folder == "docs" ? ".md" : ".jl") && push!(pages, file)
    end
    problems = reduce(vcat, [page(p, write_it) for p in pages])
    append!(problems, lint_blocks())
    foreach(println, problems)
    println(
        length(problems),
        " problem(s) in ",
        length(pages),
        " files",
        write_it ? ", formatting written" : "",
    )
    return isempty(problems) ? 0 : 1
end

exit(main("--write" in ARGS))
