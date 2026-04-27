using Test
using JET

const SCRIPT_PATH = abspath(joinpath(@__DIR__, "..", "..", "scripts", "run_logistic_analysis.jl"))

@testset "scripts/run_logistic_analysis.jl" begin
    JET.test_file(SCRIPT_PATH)
end