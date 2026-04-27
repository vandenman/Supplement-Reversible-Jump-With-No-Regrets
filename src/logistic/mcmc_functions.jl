using Distributions, StatsBase, LinearAlgebra
import ProgressMeter
import PolyaGammaHybridSamplers
using Turing
import LazyArrays
import FillArrays
import LoopVectorization
import SparseArrays

include(joinpath(@__DIR__, "polya_gamma_functions.jl"))

@model function logistic_regression(y, X)
    p = size(X, 2)
    β ~ filldist(Normal(), p)

    logits = X * β
    y ~ arraydist(LazyArrays.LazyArray(LazyArrays.@~ BernoulliLogit.(logits)))
end

@model function logistic_regression(y, X, Z_idx_list, Z_no_params)
    p = size(X, 2)

    β ~ filldist(Normal(), p)
    pᵣ = length(Z_no_params)
    β_r = Vector{Vector{eltype(β)}}(undef, pᵣ)

    Z_σ ~ filldist(InverseGamma(0.001, 0.001), pᵣ)
    for j in eachindex(β_r)
        β_r[j] ~ filldist(Normal(0.0, sqrt(Z_σ[j])), Z_no_params[j])
    end

    logits = X * β
    for (j, idxs) in enumerate(Z_idx_list)
        logits .+= β_r[j][idxs]
    end
    y ~ arraydist(LazyArrays.LazyArray(LazyArrays.@~ BernoulliLogit.(logits)))
end

@model function logistic_regression(y, X, Z_idx_list, Z_no_params, prior_σ::UnivariateDistribution)
    p = size(X, 2)

    β ~ filldist(Normal(), p)
    pᵣ = length(Z_no_params)
    β_r = Vector{Vector{eltype(β)}}(undef, pᵣ)

    Z_σ ~ filldist(prior_σ, pᵣ)
    for j in eachindex(β_r)
        β_r[j] ~ filldist(Normal(0.0, Z_σ[j]), Z_no_params[j])
    end

    logits = X * β
    for (j, idxs) in enumerate(Z_idx_list)
        logits .+= β_r[j][idxs]
    end
    y ~ arraydist(LazyArrays.LazyArray(LazyArrays.@~ BernoulliLogit.(logits)))
end