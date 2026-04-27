using Test
using JET

@testset "scripts/run_linear_regression_benchmark.jl" begin
    JET.test_file("scripts/run_linear_regression_benchmark.jl")
end