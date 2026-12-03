"""
    manuscript_output_dir(kind, [default])

Return the absolute output directory for manuscript tables or figures.
For `"tables"` and `"figures"`, the environment variables `RJMCMC_TABLES_DIR` and `RJMCMC_FIGURES_DIR` override `default`, respectively.
If no override is set, use `default`, which defaults to the subdirectory named by `kind` in the supplement root.
Relative paths are resolved against the current working directory.
Call `mkpath` on the result when the directory needs to be created.
"""
function manuscript_output_dir(kind, default = joinpath(@__DIR__, "..", "..", kind))
    return abspath(get(ENV, "RJMCMC_" * uppercase(kind) * "_DIR", default))
end
