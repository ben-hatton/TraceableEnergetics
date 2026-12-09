# The scripts of examples/ (the gallery) and validation/ (the verification studies), run as smoke tests, the studies in
# their quick variant. Opt-in, as they take minutes:
#     TE_EXAMPLES=true julia -t 4 --project=. test/runtests.jl
# Each study ends with its own @testset of checks against reference values, which then becomes part of the suite.

"""
    test_examples(scripts; root = joinpath(@__DIR__, ".."))

Include each script, `<folder>/run.jl` for a folder of the repository such as `"validation/convergence"` (or a path to a
`.jl` file), with `TE_QUICK=true`, each in a fresh
module of its own (the scripts define globals with the same names) and in a @testset named after it. The module has
its own `include`, so that the script's includes relative to `@__DIR__` work as they do when it is run on its own.
"""
function test_examples(scripts; root = joinpath(@__DIR__, ".."))
    withenv("TE_QUICK" => "true") do                                  # every script runs its quick variant
        for script in scripts
            # the script's path: a .jl file as given, otherwise <folder>/run.jl from the root of the repository
            path = endswith(script, ".jl") ? abspath(script) : abspath(joinpath(root, script, "run.jl"))
            @testset "$script" begin
                # a fresh module, with Base and Core; a module binds its own name, so it is prefixed so as not to clash
                # with a global of the script named like its folder
                mod = Module(Symbol("Example_", basename(dirname(path))))
                Core.eval(mod, :(include(p) = Base.include($mod, p)))      # include into this module, as at top level
                Base.include(mod, path)
            end
        end
    end
end
