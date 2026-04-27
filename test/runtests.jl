using Test

@testset "JET script checks" begin
    include(joinpath(@__DIR__, "scripts", "run_linear_regression_benchmark.jl"))
    include(joinpath(@__DIR__, "scripts", "run_logistic_analysis.jl"))
    include(joinpath(@__DIR__, "scripts", "run_gpcm_analysis.jl"))
end