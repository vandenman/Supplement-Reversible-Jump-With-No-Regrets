# Core linear-model MCMC machinery used by the supplement benchmark.
# This file intentionally keeps only active code paths.

import LinearAlgebra
import Random
import Distributions
import ProgressMeter
import StaticArrays
import IrrationalConstants
import LogExpFunctions
import FillArrays
import StatsBase
using StatsBase: mean

include(joinpath(@__DIR__, "..", "utils", "spike_and_slab_prior.jl"))

#region structs


struct JZSParameters{T<:Number}
    μσg::StaticArrays.MVector{3,T}
    β::Vector{T}
    γ::Vector{Int}
end
function JZSParameters(μ::T, σ::T, g::T, β::AbstractVector{T}, γ::AbstractVector{<:Integer}) where T
    JZSParameters(StaticArrays.MVector{3,T}((μ, σ, g)), β, γ)
end
function JZSParameters(μ::T, σ::T, g::T, β::AbstractVector{T}, γ::AbstractVector{<:Bool}) where T
    JZSParameters(StaticArrays.MVector{3,T}((μ, σ, g)), β, Int.(γ))
end
# could add σ²?
Base.propertynames(::JZSParameters) = (:μ, :σ, :g, :β, :γ)
Base.getproperty(m::JZSParameters,  s::Symbol) = getproperty(m, Val(s))
Base.getproperty(m::JZSParameters,  ::Val{:μ}) = getfield(m, :μσg)[1]
Base.getproperty(m::JZSParameters,  ::Val{:σ}) = getfield(m, :μσg)[2]
Base.getproperty(m::JZSParameters,  ::Val{:g}) = getfield(m, :μσg)[3]
Base.getproperty(m::JZSParameters,  ::Val{:γ}) = getfield(m, :γ)
Base.getproperty(m::JZSParameters,  ::Val{:β}) = getfield(m, :β)

Base.setproperty!(m::JZSParameters, s::Symbol, x) = Base.setproperty!(m, Val(s), x)
Base.setproperty!(m::JZSParameters, ::Val{:μ}, x) = begin getfield(m, :μσg)[1] = x; m end
Base.setproperty!(m::JZSParameters, ::Val{:σ}, x) = begin getfield(m, :μσg)[2] = x; m end
Base.setproperty!(m::JZSParameters, ::Val{:g}, x) = begin getfield(m, :μσg)[3] = x; m end
Base.setproperty!(m::JZSParameters, ::Val{:γ}, x) = setfield!(m, :γ, x)
Base.setproperty!(m::JZSParameters, ::Val{:β}, x) = setfield!(m, :β, x)


# aa = JZSParametersTest([0., 1., 2.], randn(5), rand(0:1, 5))
# aa.μ
# aa.μ = 2.
# getproperty(aa, :g)

# struct JZSParameters
#     μ::Float64
#     σ::Float64
#     g::Float64
#     β::Vector{Float64}
#     γ::Vector{Int}
# end

Base.@kwdef struct JZSInitialParameters
    μ::Union{Nothing, Float64}         = nothing
    σ::Union{Nothing, Float64}         = nothing
    g::Union{Nothing, Float64}         = nothing
    β::Union{Nothing, Vector{Float64}} = nothing
    γ::Union{Nothing, Vector{Int}}     = nothing
end


function JZS_initial_to_JZS_parameters(m, initial::JZSInitialParameters, prior_μ, prior_σ, prior_g, prior_β, prior_γ; rng = Random.default_rng())

    μ = isnothing(initial.μ) ? rand(rng, prior_μ)      : initial.μ
    σ = isnothing(initial.σ) ? rand(rng, prior_σ)      : initial.σ
    g = isnothing(initial.g) ? rand(rng, prior_g)      : initial.g
    γ = if isnothing(initial.γ)
        if m.proposal_beta isa BetaAdaptiveRWNormalProposal
            ones(Int, length(prior_γ))
        else
            rand(rng, prior_γ)
        end
    else
        initial.γ
    end
    β = isnothing(initial.β) ? rand(rng, prior_β) .* γ : initial.β

    return JZSParameters(μ, σ, g, β, γ)
    # return JZSParameters([μ, σ, g], β, γ)
end


# TODO: H and C can just be namedtuples for now
struct LinearModelData{T<:Real, U<:AbstractMatrix{T}, V<:AbstractVector{T}}
    X::U
    y::V
end

struct LinearModelSuffStats
    n::Int
    ȳ::Float64
    Syy::Float64
    Sxx::Matrix{Float64}
    chol_Sxx_full::LinearAlgebra.LowerTriangular{Float64, Matrix{Float64}}
    Sxy::Vector{Float64}
end
LinearModelSuffStats(d::LinearModelData) = LinearModelSuffStats(d.y, d.X)
function LinearModelSuffStats(y::AbstractVector, X::AbstractMatrix)
    n = length(y)
    ȳ = mean(y)
    Syy = StatsBase.var(y, corrected = false)
    # TODO: can we substitute this by the R of a Qr factorization of X?
    Sxx = StatsBase.cov(X, corrected = false) # since we need to compute it anyway we might as well store it?
    chol_Sxx_full = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Sxx, :L)).L
    SXy = vec(StatsBase.cov(X, y, corrected = false))
    LinearModelSuffStats(n, ȳ, Syy, Sxx, chol_Sxx_full, SXy)
end
struct AncillaryData{D<:LinearModelData, H, C, R}
    data::D
    suffstats::LinearModelSuffStats
    hyperparameters::H
    cache::C
    rng::R
end
function AncillaryData(data::LinearModelData, hyperparameters, cache; rng = Random.default_rng())
    suffstats = LinearModelSuffStats(data)
    AncillaryData(data, suffstats, hyperparameters, cache, rng)
end
function AncillaryData(data::LinearModelData, hyperparameters = (); rng = Random.default_rng())
    cache = (;
        chol_XtX_over_n = Dict{Vector{Int}, LinearAlgebra.LowerTriangular{Float64, Matrix{Float64}}}(),
        z   = similar(data.y, size(data.X, 2)),
        zpp = similar(data.y, size(data.X, 2), size(data.X, 2))
    )
    AncillaryData(data, hyperparameters, cache; rng)
end
AncillaryData(y::AbstractVector, X::AbstractMatrix) = AncillaryData(LinearModelData(X, y))

abstract type AbstractBVS end
abstract type AbstractDiscreteSS <: AbstractBVS end
abstract type AbstractContinuousSS <: AbstractBVS end


#endregion

#region cholesky XTX / n) or inv(XTX / n)
function choleskyUL(A::AbstractMatrix)
    # based on https://math.stackexchange.com/a/1372482
    # returns UpperTriangular U such that U * U' = A
    issymmetric(A) || throw(ArgumentError("Matrix must be symmetric"))
    return choleskyUL(Symmetric(A))

end
choleskyUL(As::LinearAlgebra.Symmetric) = choleskyUL(LinearAlgebra.LowerTriangular, As)
function choleskyUL(::Type{T}, As::LinearAlgebra.Symmetric) where T<:Union{LinearAlgebra.LowerTriangular, LinearAlgebra.UpperTriangular}
    if T === LinearAlgebra.LowerTriangular
        prop1 = :U
        prop2 = :L
    else
        prop1 = :L
        prop2 = :U
    end
    # r = reverse(axes(As, 1))
    r = size(As, 1):-1:1
    chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(view(As, r, r), prop1))
    return T(getproperty(chol, prop1)[r, r])
end

# TestItemRunner.@testitem "CholeskyUL" begin

#     for p in (5, 50, 150)

#         B = randn(p, p)
#         A = B * B'
#         for i in diagind(A)
#             A[i] = abs(A[i])
#         end

#         chol_U  = choleskyUL(LinearAlgebra.UpperTriangular, Symmetric(A, :U))
#         chol_L0 = choleskyUL(A)
#         chol_L1 = choleskyUL(Symmetric(A, :L))

#         @test chol_U  isa LinearAlgebra.UpperTriangular
#         @test chol_L0 isa LinearAlgebra.LowerTriangular
#         @test chol_L1 isa LinearAlgebra.LowerTriangular

#         @test LinearAlgebra.mul!(B, chol_U,   chol_U') ≈ A
#         @test LinearAlgebra.mul!(B, chol_L0', chol_L0) ≈ A
#         @test LinearAlgebra.mul!(B, chol_L1', chol_L1) ≈ A

#     end
# end

function compute_chol_of_invXTX_over_n(idx::AbstractVector{Int}, Sxx::AbstractMatrix)
    Sxx_sub = @view Sxx[idx, idx]
    L = choleskyUL(LinearAlgebra.LowerTriangular, LinearAlgebra.Symmetric(Sxx_sub, :L))#.L
    LinearAlgebra.inv!(L)
    return L
end
function compute_chol_of_XTX_over_n(idx::AbstractVector{Int}, Sxx::AbstractMatrix)
    Sxx_sub = @view Sxx[idx, idx]
    cholesky(LinearAlgebra.Symmetric(Sxx_sub, :L)).L
end
compute_chol_of_invXTX_over_n_or_invXTX_over_n(idx::AbstractVector{Int}, Sxx::AbstractMatrix, inv::Bool) = inv ? compute_chol_of_invXTX_over_n(idx, Sxx) : compute_chol_of_XTX_over_n(idx, Sxx)

function get_chol_of_invXTX_over_n(idx::AbstractVector{Int}, Sxx::AbstractMatrix, cache, inverse::Bool = true, use_cache::Bool = true)

    use_cache || return compute_chol_of_invXTX_over_n_or_invXTX_over_n(idx, Sxx, inverse)

    if length(cache) < 100_000
        return get!(cache, copy(idx)) do
            compute_chol_of_invXTX_over_n_or_invXTX_over_n(idx, Sxx, inverse)
        end
    else
        return get(cache, idx) do
            compute_chol_of_invXTX_over_n_or_invXTX_over_n(idx, Sxx, inverse)
        end
    end
end
#endregion

#region prior β
function dprior_beta_dist_suffstats(parameters::JZSParameters, ancillary::AncillaryData, m::AbstractBVS, use_cache::Bool = true)
    γ = parameters.γ
    β = parameters.β

    if m isa MOMS2 && all(iszero, γ)
        log_density = SpikeAndSlabPrior(sum(γ), MvNormal(Float64[], Float64[;;]))
    else

        idx = m isa MOMS2 ? findall(isone, γ) : collect(1:length(γ))
        # idx = findall(isone, γ)

        Sxx = ancillary.suffstats.Sxx
        n   = ancillary.suffstats.n

        # _, chol_invXtX = get_chol_of_invXTX_and_invXTX(Int.(γ), ancillary.data.X, ancillary.cache.chol_XtX_over_n, false)
        # chol_prior_covmat2 = chol_invXtX * (sqrt(parameters.g) * parameters.σ)
        # log_density = logpdf(MvNormal(PDMats.PDMat(Cholesky(chol_prior_covmat2))), β[idx])

        chol_invXtX0 = get_chol_of_invXTX_over_n(idx, Sxx, ancillary.cache.chol_XtX_over_n, true, use_cache)
        # chol_invXtX * chol_invXtX' ≈ inv(Symmetric(Sxx[idx, idx]))

        zpp = ancillary.cache.zpp
        zpp_reshaped = reshape(view(vec(zpp), range(stop = length(chol_invXtX0))), size(chol_invXtX0, 1), size(chol_invXtX0, 2))

        # TODO: this hits the triangular bounds check...
        copyto!(zpp_reshaped, chol_invXtX0)

        chol_invXtX = LinearAlgebra.LowerTriangular(zpp_reshaped)
        chol_invXtX .*= (sqrt(parameters.g) * parameters.σ / sqrt(n))

        # @show chol_invXtX
        # Infiltrator.@infiltrate
        maybe_lmul!(m, parameters, chol_invXtX)

        # uncomment to verify correctness of custom implementation
        ref_dist = Distributions.MvNormal(PDMats.PDMat(LinearAlgebra.Cholesky(copy(chol_invXtX))))
        return SpikeAndSlabPrior(γ, ref_dist)

    end

end

function dprior_beta_suffstats(parameters::JZSParameters, ancillary::AncillaryData, m::AbstractBVS, use_cache::Bool = true)

    γ = parameters.γ
    β = parameters.β

    if m isa MOMS2 && all(iszero, γ)
        log_density = zero(eltype(β))
    else

        idx = m isa MOMS2 ? findall(isone, γ) : collect(1:length(γ))
        # idx = findall(isone, γ)

        Sxx = ancillary.suffstats.Sxx
        n   = ancillary.suffstats.n

        # _, chol_invXtX = get_chol_of_invXTX_and_invXTX(Int.(γ), ancillary.data.X, ancillary.cache.chol_XtX_over_n, false)
        # chol_prior_covmat2 = chol_invXtX * (sqrt(parameters.g) * parameters.σ)
        # log_density = logpdf(MvNormal(PDMats.PDMat(Cholesky(chol_prior_covmat2))), β[idx])

        chol_invXtX0 = get_chol_of_invXTX_over_n(idx, Sxx, ancillary.cache.chol_XtX_over_n, true, use_cache)
        # chol_invXtX * chol_invXtX' ≈ inv(Symmetric(Sxx[idx, idx]))

        zpp = ancillary.cache.zpp
        zpp_reshaped = reshape(view(vec(zpp), range(stop = length(chol_invXtX0))), size(chol_invXtX0, 1), size(chol_invXtX0, 2))

        # TODO: this hits the triangular bounds check... what about LinearAlgebra.copytri!?
        copyto!(zpp_reshaped, chol_invXtX0)

        chol_invXtX = LinearAlgebra.LowerTriangular(zpp_reshaped)
        try
            chol_invXtX .*= (sqrt(parameters.g) * parameters.σ / sqrt(n))
        catch e
            @show chol_invXtX, parameters, n
            rethrow(e)
        end

        # @show chol_invXtX
        # Infiltrator.@infiltrate
        maybe_lmul!(m, parameters, chol_invXtX)
        # @show chol_invXtX


        # logdet_mvn_over2 = -LinearAlgebra.logdet(chol_invXtX)
        # z = view(ancillary.cache.z, 1:length(idx))
        # ldiv!(z, chol_invXtX', @view β[idx])
        # mul!(z, chol_invXtX', @view β[idx])

        _mvnormal_c0 = let
            ldcd = LinearAlgebra.logdet(chol_invXtX)
            -(size(chol_invXtX, 1) * oftype(ldcd, IrrationalConstants.log2π)) / 2 - ldcd
        end
        @inbounds _sqmahal = let
            z = view(ancillary.cache.z, range(stop = length(idx)))
            LinearAlgebra.ldiv!(z, chol_invXtX, @view β[idx])
            sum(abs2, z)
        end
        log_density = _mvnormal_c0 - _sqmahal / 2

        # the stuff below allocates like crazy so we use a custom implementation of the mvnormal
        # zpp = ancillary.cache.zpp
        # zpp_reshaped = reshape(view(vec(zpp), range(stop = length(chol_invXtX))), size(chol_invXtX, 1), size(chol_invXtX, 2))
        # LinearAlgebra.mul!(zpp_reshaped, chol_invXtX, chol_invXtX')
        # Σ_pd = PDMats.PDMat(zpp_reshaped, LinearAlgebra.Cholesky(chol_invXtX))
        # log_density = Distributions.logpdf(Distributions.MvNormal(Σ_pd), @view β[idx])

        # uncomment to verify correctness of custom implementation
        # ref_dist = Distributions.MvNormal(PDMats.PDMat(LinearAlgebra.Cholesky(chol_invXtX)))
        # ref_log_density = Distributions.logpdf(ref_dist, @view β[idx])
        # if !(log_density ≈ ref_log_density)
        #     Infiltrator.@infiltrate
        #     @assert log_density ≈ ref_log_density
        # end

        #=
        chol_XtX = get_chol_of_XTX_over_n(idx, Sxx, ancillary.cache.chol_XtX_over_n, use_cache)
        # do NOT modify this in place because that modifies the cache!
        chol_XtX = chol_XtX ./ (sqrt(parameters.g) * parameters.σ / sqrt(n))
        # this allocates a bit too much for my preference...
        log_density = logpdf(MvNormalCanon(FillArrays.Zeros(length(idx)), FillArrays.Zeros(length(idx)), PDMats.PDMat(Cholesky(chol_XtX))), β[idx])
        =#

    end

    return log_density

end
# function dprior_beta_suffstats(parameters::JZSParameters, ancillary::AncillaryData, m::AbstractBVS, use_cache::Bool = true)

#     # 1. Handle MOMS2 edge case: Empty model (all gammas are 0) has log-density 0.0
#     #    (or technically undefined/point mass, but standard implementation treats it as 0 contribution to ratio)
#     if m isa MOMS2 && all(iszero, parameters.γ)
#         return zero(eltype(parameters.β))
#     end

#     γ = parameters.γ
#     idx = findall(isone, γ)

#     # 2. Edge case: If gamma is not all zero but empty (should represent same state, but for safety)
#     if isempty(idx)
#         return zero(eltype(parameters.β))
#     end

#     # 3. Use Precision Matrix Formulation
#     #    We avoid computing the inverse of Sxx.
#     #    The Prior Precision P = (n * Sxx) / (g * σ²)

#     # Extract Sxx submatrix (This is O(p^2) memory copy, usually acceptable for small p)
#     # For extreme performance, one could use a view, but Cholesky often copies anyway.
#     Sxx_sub = view(ancillary.suffstats.Sxx, idx, idx)

#     # Compute Cholesky of Sxx directly: Sxx = L * L'
#     # Note: We rely on Julia's Cholesky which is highly optimized.
#     L = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Sxx_sub)).L

#     n = ancillary.suffstats.n
#     g = parameters.g
#     σ = parameters.σ
#     k = length(idx)

#     # 4. Calculate Log Determinant of Precision Matrix P
#     #    log|P| = log| (n/(gσ²)) * Sxx |
#     #           = k * log(n) - k * log(g * σ²) + log|Sxx|
#     #    log|Sxx| = 2 * sum(log, diag(L))

#     val_log_det_Sxx = 2 * sum(log, LinearAlgebra.diag(L))
#     val_log_det_prec = k * log(n) - k * log(g * abs2(σ)) + val_log_det_Sxx

#     # 5. Calculate Quadratic Form: β' P β
#     #    β' P β = β' * (n/(gσ²)) * Sxx * β
#     #           = (n/(gσ²)) * β' * L * L' * β
#     #           = (n/(gσ²)) * || L' * β ||²

#     β_sub = view(parameters.β, idx)

#     # Reuse pre-allocated cache for temporary vector z if available to avoid allocation
#     # The file's ancillary.cache.z is size P, which is perfect.
#     z = view(ancillary.cache.z, 1:k)

#     # z = L' * β_sub
#     LinearAlgebra.mul!(z, L', β_sub)

#     val_quad_form = (n / (g * abs2(σ))) * sum(abs2, z)

#     # 6. Final Log PDF
#     #    log π(β) = -0.5 * ( k*log(2π) - log|P| + β'Pβ )
#     return -0.5 * (k * IrrationalConstants.log2π - val_log_det_prec + val_quad_form)
# end

dprior_μσ²(parameters::JZSParameters) = -log(abs2(parameters.σ))

function dprior_g(parameters::JZSParameters, ancillary::AncillaryData)
    Distributions.logpdf(Distributions.InverseGamma(1 / 2, ancillary.suffstats.n / 2), parameters.g)
end

#endregion

#region moms
abstract type AbstractGammaProposal end
abstract type AbstractBetaProposal end
abstract type AbstractBetaRWNormalProposal{T <: Distributions.VariateForm} <: AbstractBetaProposal end
const AbstractUvBetaRWNormalProposal = AbstractBetaRWNormalProposal{Distributions.Univariate}
const AbstractMvBetaRWNormalProposal = AbstractBetaRWNormalProposal{Distributions.Multivariate}

function rand_gamma(d::AbstractGammaProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    proposal = JZSParameters(parameters.μ, parameters.σ, parameters.g, copy(parameters.β), copy(parameters.γ))
    return rand_gamma!(proposal, d, parameters, i, ancillary) # should all return proposal.γ
end

function rand_beta(d::AbstractBetaProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    proposal = JZSParameters(parameters.μ, parameters.σ, parameters.g, copy(parameters.β), copy(parameters.γ))
    return rand_beta!(proposal, d, parameters, i, ancillary) # should all return proposal.β
end

struct GammaBasProposal{T} <: AbstractGammaProposal where {T <: Distributions.Categorical}
    d::T
end
function rand_gamma!(proposal::JZSParameters, d::GammaBasProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    Distributions.rand!(ancillary.rng, d.d, proposal.γ)
    return proposal.γ
end
function logpdf_gamma(d::GammaBasProposal, proposal::JZSParameters, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    logpdf(d.d, proposal.γ)
end

struct GammaDeterministicProposal <: AbstractGammaProposal
end

function rand_gamma!(proposal::JZSParameters, d::GammaDeterministicProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    proposal.γ[i] = 1 - parameters.γ[i]
    return proposal.γ
end

function logpdf_gamma(d::GammaDeterministicProposal, proposal::JZSParameters, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    0.0
end

struct GammaAddDeleteProposal <: AbstractGammaProposal
    p_add::Float64
end

function rand_gamma!(proposal::JZSParameters, d::GammaAddDeleteProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    γₜ = parameters.γ
    newvalue = rand(ancillary.rng) <= d.p_add ? one(eltype(γₜ)) : zero(eltype(γₜ))

    # which indices (TRUE/ FALSE) can become the new value?
    gamma_lgl = γₜ .== (1 - newvalue)

    # edge case, no indices are eligible for the update
    if all(iszero, gamma_lgl)
        newvalue = 1 - newvalue
        gamma_lgl .= .!gamma_lgl
    end

    # which indices (1, 2, 3, ..) can become the new value?
    which_gamma_lgl = findall(gamma_lgl)

    # sample one uniformly at random
    new_gamma_idx = rand(ancillary.rng, which_gamma_lgl)

    proposal.γ[new_gamma_idx] = newvalue

    return proposal.γ
end

function logpdf_gamma(d::GammaAddDeleteProposal, proposal::JZSParameters, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    γₚ = proposal.γ
    γₜ = parameters.γ

    # we don't need idx?
    idx = findfirst(γₜ .!= γₚ)
    value = γₚ[idx]

    sum_gamma = sum(γₜ)
    edge_case = !iszero(sum_gamma) && sum_gamma != length(γₜ)

    # TODO: avoid allocation with any/ all?
    gamma_lgl = γₜ .== (1 - value)
    log_probability = -log(sum(gamma_lgl)) + log(d.p_add) * edge_case

    return log_probability
end

struct GammaAddDeleteSwapProposal <: AbstractGammaProposal
    p_add::Float64
    p_swap::Float64
end

function rand_gamma!(proposal::JZSParameters, d::GammaAddDeleteSwapProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    γₜ = parameters.γ
    p_add, p_swap = d.p_add, d.p_swap
    sum_gamma = sum(γₜ)
    if iszero(sum_gamma) || sum_gamma == length(γₜ) || rand(ancillary.rng) <= (1 - p_swap)  # add/ delete move
        return rand_gamma!(proposal, GammaAddDeleteProposal(p_add), parameters, i, ancillary)
    end

    gamma_1 = findall(isone, γₜ)
    gamma_0 = findall(iszero, γₜ)

    gamma_idx_1_to_0 = rand(ancillary.rng, gamma_1)
    gamma_idx_0_to_1 = rand(ancillary.rng, gamma_0)

    γₚ = proposal.γ
    γₚ[gamma_idx_1_to_0] = 0
    γₚ[gamma_idx_0_to_1] = 1

    return proposal.γ

end

function logpdf_gamma(d::GammaAddDeleteSwapProposal, proposal::JZSParameters, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    γₚ = proposal.γ
    γₜ = parameters.γ

    γₜ = parameters.γ
    sum_gamma = sum(γₜ)
    edge_case = iszero(sum_gamma) || sum_gamma == length(γₜ)
    non_swap_event = isone(mapreduce(!=, +, γₚ, γₜ))
    if edge_case || non_swap_event
        return logpdf_gamma(GammaAddDeleteProposal(d.p_add), proposal, parameters, i, ancillary) +
            !edge_case * non_swap_event * log(1 - d.p_swap)
    end

    gamma_1 = findall(isone, γₜ)
    gamma_0 = findall(iszero, γₜ)

    log_prob_pick_1 = -log(length(gamma_1))
    log_prob_pick_0 = -log(length(gamma_0))

    return log_prob_pick_1 + log_prob_pick_0 + log(d.p_swap)

end

# technically a static proposal, but we can use the same interface as for the random walk
struct BetaStdNormalProposal <: AbstractUvBetaRWNormalProposal
end
struct BetaAdaptiveRWNormalProposal <: AbstractUvBetaRWNormalProposal
    σ::Vector{Float64}
    warmup1::Int
    warmup2::Int
end
BetaAdaptiveRWNormalProposal(P::Integer, warmup1::Integer, warmup2::Integer) = BetaAdaptiveRWNormalProposal(ones(P), warmup1, warmup2)

struct BetaRWNormalProposal <: AbstractUvBetaRWNormalProposal
    σ::Vector{Float64}
end

to_dist(d::BetaAdaptiveRWNormalProposal, βₜ, i) = Distributions.Normal(βₜ[i], d.σ[i])
to_dist(d::BetaRWNormalProposal,         βₜ, i) = Distributions.Normal(βₜ[i], d.σ[i])
to_dist( ::BetaStdNormalProposal,        βₜ, i) = Distributions.Normal(0,          1)

maybe_adapt!(::AbstractBetaProposal, ::Real, ::Int, ::Integer) = return
function maybe_adapt!(d::BetaAdaptiveRWNormalProposal, log_acceptance::Real, i::Int, iter::Integer)

    # iter % 10_000 == 0 && @info "Adaptation status for beta[$i]: σ = $(d.σ[i]) at iteration $iter"
    if (iter >= d.warmup1 + d.warmup2)
        return
    end

    d.σ[i] = adapt!(iter, d.σ[i], log_acceptance)
    # iter % 10_000 == 0 && @info "new σ = $(d.σ[i])"

end

function adapt!(iter::Integer, σ::Real, log_prob::Real)

    # prob = log_prob > zero(log_prob) ? one(log_prob) : exp(log_prob)

    # σ += (prob - 0.234) * inv(iter ^ 0.75)
    # σ = σ < inv(iter) ? inv(iter) : σ
    # return σ

    # Optimal target acceptance rate for 1D (scalar) Metropolis moves is 0.44
    # (0.234 is for high-dimensional vectors)
    target_accept = 0.44

    # Convert log_prob safely; cap acceptance probability at 1.0
    prob = log_prob > zero(log_prob) ? one(log_prob) : exp(log_prob)

    # Learning rate decay
    γ = inv(iter ^ 0.75)

    # Update on log-scale to naturally ensure σ > 0
    # If prob > target, we increase σ (to lower acceptance)
    # If prob < target, we decrease σ (to raise acceptance)
    log_σ = log(σ) + γ * (prob - target_accept)

    return exp(log_σ)

end

function rand_beta!(proposal::JZSParameters, d::AbstractUvBetaRWNormalProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    idx = findall(parameters.γ .!= proposal.γ) # TODO: always allocates!
    rand_beta_idx!(proposal, d, parameters, idx, ancillary)
end
function rand_beta_idx!(proposal::JZSParameters, d::AbstractUvBetaRWNormalProposal, parameters::JZSParameters, idx::Integer, ancillary::AncillaryData)
    proposal.β[idx] = isone(proposal.γ[idx]) ? rand(ancillary.rng, to_dist(d, parameters.β, idx)) : zero(eltype(proposal.β))
    return proposal.β
end
function rand_beta_idx!(proposal::JZSParameters, d::AbstractUvBetaRWNormalProposal, parameters::JZSParameters, idx::Vector{<:Integer}, ancillary::AncillaryData)
    foreach(i -> rand_beta_idx!(proposal, d, parameters, i, ancillary), idx)
    return proposal.β
end

function logpdf_beta(d::AbstractUvBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)
    γₚ  = proposal.γ
    γₜ  = parameters.γ
    idx = findall(γₚ .!= γₜ .&& isone.(γₚ))
    return logpdf_beta_idx(d, proposal, parameters, ancillary, idx)
end
function logpdf_beta_idx(d::AbstractUvBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData, idx::Union{Int, AbstractVector})
    βₚ = proposal.β
    isempty(idx) && return zero(eltype(βₚ))
    return sum(i -> Distributions.logpdf(to_dist(d, parameters.β, i), βₚ[i]), idx)
end

function rand_beta!(proposal::JZSParameters, d::AbstractMvBetaRWNormalProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    βₚ = proposal.β
    idx = findall(parameters.γ .!= proposal.γ) # TODO: always allocates!
    # dist = to_dist(d, proposal, parameters, ancillary)
    # @show idx, dist
    Distributions.rand!(ancillary.rng, to_dist(d, proposal, parameters, ancillary, true), view(βₚ, idx))
    return βₚ
end
function logpdf_beta(d::AbstractMvBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)
    βₚ = proposal.β
    idx = findall(parameters.γ .!= proposal.γ .&& isone.(proposal.γ))
    # Q: isn't this wrong? see Eq 19 and 20? A: Actually, probably correct, because it's flipped and there is at most one term
    isempty(idx) && return zero(eltype(βₚ))
    # dist = to_dist(d, proposal, parameters, ancillary)
    # @show idx, dist
    return Distributions.logpdf(to_dist(d, proposal, parameters, ancillary), view(βₚ, idx))
end

# So this doesn't fit the common interface, because the proposal constains a deterministic and a random part
# for now we just explicitly overwrite the relevant methods

struct BetaForsterProposal <: AbstractMvBetaRWNormalProposal
    β_star  ::Vector{Float64}
    σ²_star ::Float64
end

BetaForsterProposal(β_star::AbstractVector{Float64}, σ²_star::Float64) = BetaForsterProposal(β_star, σ²_star)
function BetaForsterProposal(y::AbstractVector{Float64}, X::AbstractMatrix{Float64})
    # There are more options than just glm?
    lm_fit = GLM.lm(X, y)
    β_star = GLM.coef(lm_fit)
    σ²_star = StatsBase.var(GLM.residuals(lm_fit))
    BetaForsterProposal(β_star, σ²_star)
end

function dist_and_transform(d::BetaForsterProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)

    # need modify to actually modify the deterministic part of the proposal
    # we only want to do this in the rand call and not in the logpdf call

    βₚ = proposal.β
    γₚ = proposal.γ
    βₜ = parameters.β
    γₜ = parameters.γ

    idx_c = findall(isone, γₜ)
    idx_p = findall(isone, γₚ)
    p_c = length(idx_c)
    p_p = length(idx_p)

    β_star = d.β_star
    σ²_star = d.σ²_star

    X = ancillary.data.X
    # η_star = X * β_star

    if p_c < p_p

        idx₁ = idx_c
        idx₂ = idx_p

    else

        idx₁ = idx_p
        idx₂ = idx_c

    end

    idxₛ = setdiff(idx₂, idx₁)
    permutation    = [idx₁; idxₛ]
    invpermutation = idx₁

    # X₁ = @view X[:, idx₁]
    # X₂ = @view X[:, idx₂]
    # S  = @view X[:, idxₛ]

    # inv_XTX = ancillary.suffstats.chol_Sxx_full

    Sxx = ancillary.suffstats.chol_Sxx_full * ancillary.suffstats.chol_Sxx_full'

    X₁TX₁_div_n      = @view(Sxx[idx₁, idx₁])
    inv_X₁TX₁_mult_n = inv(LinearAlgebra.Symmetric(X₁TX₁_div_n))
    X₁S_div_n        = Sxx[idx₁, idxₛ]
    inv_XTX_X₁S      = inv_X₁TX₁_mult_n * X₁S_div_n

    # inv_XTX = inv(Symmetric(X₁' * X₁))
    # inv_XTX_X₁S = inv_XTX * (X₁' * S)
    # temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
    # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
    # temp = inv(S' * (I - P₁) * S)

    # temp = inv(S'* S - S' * X₁ * temp0 * S)
    # temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)
    temp_without_div_N = inv(Sxx[idxₛ, idxₛ] - Sxx[idxₛ, idx₁] * inv_XTX_X₁S)
    temp = temp_without_div_N / ancillary.suffstats.n

    Σ₁ = temp * σ²_star
    # μ₁ = temp * S' * (I - P₁) * η_star

    # μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)
    # μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))
    μ₁ = temp_without_div_N * Sxx[idxₛ, :] * β_star - temp_without_div_N * Sxx[idxₛ, idx₁] * inv_X₁TX₁_mult_n * Sxx[idx₁, :] * β_star

    # Infiltrator.@infiltrate
    transformation = LinearAlgebra.diagm(0 => ones(length(idx₁) + size(inv_XTX_X₁S, 2)))
    transformation[axes(inv_XTX_X₁S, 1), end-(size(inv_XTX_X₁S, 2)-1):end] .= .- inv_XTX_X₁S
    # transformation ≈ [
    #     I                       -inv_XTX_X₁S
    #     zeros(1, length(idx₁))   I
    # ]

    d_slab = Distributions.MvNormal(μ₁, LinearAlgebra.Symmetric(Σ₁))

    return (dist = d_slab, transformation = LinearAlgebra.UnitUpperTriangular(transformation), permutation = permutation, invpermutation = invpermutation)

        # Infiltrator.@infiltrate
#=
    if p_c < p_p # add move

        # Infiltrator.@infiltrate


        # Infiltrator.@infiltrate
        #= TODO to ensure complexity is independent of n

        X₁' * X₁ ≈ n * Sxx[idx_c, idx_c]
        inv(Symmetric(X₁' * X₁)) ≈ inv(Sxx[idx_c, idx_c]) / n

        in temp0 * η_star we have

        X₁' * X * β_star ≈ n * Sxx[:, idx_c]' * β_star

        in temp0 * S we have

        X₁' * S ≈ n * Sxx[idx_c, setdiff(idx_p, idx_c)]

        in S'* S we have

        S'* S ≈ n * Sxx[setdiff(idx_p, idx_c), setdiff(idx_p, idx_c)]

        =#

        X₁ = @view X[:, idx_c]
        X₂ = @view X[:, idx_p]
        S  = @view X[:, setdiff(idx_p, idx_c)]

#         # note: this is written down to match the equations closely, not to be efficient.
        inv_XTX = inv(Symmetric(X₁' * X₁))
        inv_XTX_X₁S = inv_XTX * (X₁' * S)

        # temp = inv(S'* S - S' * X₁ * temp0 * S)
        temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star

        # μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))

        transformation = [
            I               -inv_XTX_X₁S
            zeros(1, p_c)   I
        ]

        d_slab = MvNormal(μ₁, Σ₁)

        idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
        # this is not done at this point because we only want to modify the proposal in the rand call
        # u = rand(d_slab)
        # βₚ[idx_p′] = transformation * [βₜ[idx_c]; u]

        return (dist = d_slab, transformation = transformation, permutation = idx_p′, invpermutation = idx_c)

        # transformation \ beta_p[idx_p′] ≈ [beta_c[idx_c]; u₁] # invertible


    else # delete move

        # Infiltrator.@infiltrate

        X₁ = @view X[:, idx_p]
        X₂ = @view X[:, idx_c]
        S  = @view X[:, setdiff(idx_c, idx_p)]

        inv_XTX = inv(Symmetric(X₁' * X₁))
        inv_XTX_X₁S = inv_XTX * (X₁' * S)

        temp0 = inv(Symmetric(X₁' * X₁)) * X₁'

        transformation = UnitUpperTriangular([
            I               -inv_XTX_X₁S
            zeros(1, p_p)   I
        ])


        idx_p′ = [idx_p; setdiff(idx_c, idx_p)]

        # this is not done at this point because we only want to modify the proposal in the rand call
        # βₚ[idx_p]..., u₁ = transformation \ βₜ[idx_p′]

        # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

        # compute proposal density
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)
        temp = inv(S'* S - S' * X₁ * temp0 * S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

        d_slab = MvNormal(μ₁, Σ₁)

        return (dist = d_slab, transformation = transformation, permutation = idx_p, invpermutation = idx_p′)

    end
=#
end

function rand_beta!(proposal::JZSParameters, d::AbstractMvBetaRWNormalProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    βₚ = proposal.β
    βₜ = parameters.β

    dist, transformation, idxₚ, idxₜ = dist_and_transform(d, proposal, parameters, ancillary)

    if sum(parameters.γ) < sum(proposal.γ)
        # Infiltrator.@infiltrate
        u = rand(ancillary.rng, dist)
        βₚ[idxₚ] = transformation * [βₜ[idxₜ]; u]

        # transformation \ βₚ[idxₚ] ≈ [βₜ[idxₜ]; u]

        # for an add move

        # idx_c = findall(isone, parameters.γ)
        # idx_p = findall(isone, proposal.γ)
        # β₂⁽¹⁾ = βₚ[idx_c]
        # β₂⁽²⁾ = βₚ[setdiff(idx_p, idx_c)]
        # @assert βₜ[isone.(parameters.γ)] ≈ β₂⁽¹⁾ + transformation[1:end-1, end] * β₂⁽²⁾ # check page 110

    else
        βₚ[idxₜ]..., _ = transformation \ βₜ[idxₚ]
        βₚ[last(idxₚ)] = zero(eltype(βₚ))


        # βₚ[idxₚ], u₁ = transformation \ βₜ[idxₜ]
        # βₜ[idxₜ] ≈ transformation * [βₚ[idxₚ]; u₁] # invertible

    end

    return βₚ
end
function logpdf_beta(d::AbstractMvBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)

    βₚ = proposal.β
    idx = findall(parameters.γ .!= proposal.γ .&& isone.(proposal.γ))

    # Q: isn't this wrong? see Eq 19 and 20? A: Actually, probably correct, because it's flipped and there is at most one term
    # not for the swap move though, but there this branch would never be returned
    isempty(idx) && return zero(eltype(βₚ))

    dist, transformation, idxₚ, idxₜ = dist_and_transform(d, proposal, parameters, ancillary)

    # get u

    # βₜ = parameters.β


    # _, u = transformation \ βₚ[idxₚ]

    # check reversibility
    βₜ_rep..., u = transformation \ βₚ[idxₚ]
    @assert parameters.β[idxₜ] ≈ βₜ_rep

    # Infiltrator.@infiltrate length(βₜ_rep) > 1
    return Distributions.logpdf(dist, [u])

end


function loglikelihood_ratio_beta_suffstats(ancillary::AncillaryData, β1, β2, σ)

    (; n, chol_Sxx_full, Sxy) = ancillary.suffstats
    # (; n, chol_Sxx_full, Sxy) = ss
    z = ancillary.cache.z

    z .= β1 .- β2
    v0 = -2 * LinearAlgebra.dot(z, Sxy)
    # v0 ≈ -2 * β1' * Sxy + 2 * β2' * Sxy

    LinearAlgebra.mul!(z, chol_Sxx_full', β1)
    v1 = sum(abs2, z)
    # n * v1 ≈ β1' * X' * X * β1

    LinearAlgebra.mul!(z, chol_Sxx_full', β2)
    v2 = sum(abs2, z)
    # n * v2 ≈ β2' * X' * X * β2


    # sum(abs2, y .- μ .- X * β1) ≈
    #     (y .- μ .- X * β1)' * (y .- μ .- X * β1) ≈
    #     y'* y + n * abs2(μ) + β1'* X' * X * β1 +
    #         - 2 * y' * μ * ones(n) +
    #         - 2 * y'* X * β1



    # -n / (2σ^2) * (v0 + v1 - v2) ≈ (
    #     -1 / (2σ²) * (sum(abs2, y .- μ .- X * β1) - sum(abs2, y .- μ .- X * β2))
    # ) ≈ (
    #     -1 / (2σ²) * ((-2* y' * X * β1 + β1' * X' * X * β1) - (-2 * y' * X * β2 + β2' * X' * X * β2))
    # )

    return -n / (2σ^2) * (v0 + v1 - v2)

end


#=
# this interface would be nice if we could construct a MvNormal _without_ allocations
function get_dist(d::BetaForsterProposal, beta_c::AbstractVector, gamma_p::AbstractVector, gamma_c::AbstractVector,
    data,
    args...
)

    idx_c = findall(isone, gamma_c)
    idx_p = findall(isone, gamma_p)
    p_c = length(idx_c)
    p_p = length(idx_p)

    β_star = d.β_star
    σ²_star = d.σ²_star

    X = data.X
    beta_p = zeros(length(beta_c))
    η_star = X * β_star

    if p_c < p_p # add move

        X₁ = @view X[:, idx_c]
        X₂ = @view X[:, idx_p]
        S  = @view X[:, setdiff(idx_p, idx_c)]

        # Infiltrator.@infiltrate
        #= TODO to ensure complexity is independent of n

        X₁' * X₁ ≈ n * Sxx[idx_c, idx_c]
        inv(Symmetric(X₁' * X₁)) ≈ inv(Sxx[idx_c, idx_c]) / n

        in temp0 * η_star we have

        X₁' * X * β_star ≈ n * Sxx[:, idx_c]' * β_star

        in temp0 * S we have

        X₁' * S ≈ n * Sxx[idx_c, setdiff(idx_p, idx_c)]

        in S'* S we have

        S'* S ≈ n * Sxx[setdiff(idx_p, idx_c), setdiff(idx_p, idx_c)]

        =#

        # note: this is written down to match the equations closely, not to be efficient.
        temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)

        temp = inv(S'* S - S' * X₁ * temp0 * S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star

        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

        # @show MvNormal(μ₁, Σ₁)
        return MvNormal(μ₁, Σ₁)

        transformation = [
            I               -temp0 * S
            zeros(1, p_c)   I
        ]

        # idx_p′ reorders so that u₁ comes on the correct spot
        idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
        beta_p[idx_p′] = transformation * [beta_c[idx_c]; u₁]
        # transformation \ beta_p[idx_p′] ≈ [beta_c[idx_c]; u₁] # invertible

        # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        # if isone(length(u₁))
            # lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
        # else
        # @show μ₁, Σ₁, u₁

        lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
        # logpdf(MvNormal(μ₁, Σ₁), u₁)
        # end

    else # delete move

        X₁ = @view X[:, idx_p]
        X₂ = @view X[:, idx_c]
        S  = @view X[:, setdiff(idx_c, idx_p)]

        temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        transformation = UnitUpperTriangular([
            I               -temp0 * S
            zeros(1, p_p)   I
        ])

        idx_p′ = [idx_p; setdiff(idx_c, idx_p)]


        beta_p[idx_p]..., u₁ = transformation \ beta_c[idx_p′]

        # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

        # compute proposal density
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)
        temp = inv(S'* S - S' * X₁ * temp0 * S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

        # if isone(length(u₁))
        #     lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
        # else
        # @show μ₁, Σ₁, u₁
        lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        # end

    end

end

function rand_beta_old!(proposal::JZSParameters, d::BetaForsterProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)

    βₚ = proposal.β
    γₚ = proposal.γ
    βₜ = parameters.β
    γₜ = parameters.γ

    idx_c = findall(isone, γₜ)
    idx_p = findall(isone, γₚ)
    p_c = length(idx_c)
    p_p = length(idx_p)

    # @show d, beta_c, gamma_p, gamma_c
    # @assert !(p_c < p_p)# || p_c <= 1)

    β_star = d.β_star
    σ²_star = d.σ²_star

    X = ancillary.data.X
    βₚ = zeros(length(βₜ))
    η_star = X * β_star


    if p_c < p_p # add move

        X₁ = @view X[:, idx_c]
        X₂ = @view X[:, idx_p]
        S  = @view X[:, setdiff(idx_p, idx_c)]

        # note: this is written down to match the equations closely, not to be efficient.
        temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)

        temp = inv(S'* S - S' * X₁ * temp0 * S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star

        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

        # @show MvNormal(μ₁, Σ₁)
        u₁ = rand(MvNormal(μ₁, Σ₁))

        transformation = [
            I               -temp0 * S
            zeros(1, p_c)   I
        ]

        # idx_p′ reorders so that u₁ comes on the correct spot
        idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
        βₚ[idx_p′] = transformation * [βₜ[idx_c]; u₁]

        β₂⁽¹⁾ = βₚ[idx_c]
        β₂⁽²⁾ = βₚ[setdiff(idx_p, idx_c)]
        @assert βₜ[idx_c] ≈ β₂⁽¹⁾ + temp0 * S * β₂⁽²⁾


    else # delete move

        X₁ = @view X[:, idx_p]
        X₂ = @view X[:, idx_c]
        S  = @view X[:, setdiff(idx_c, idx_p)]

        temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        transformation = UnitUpperTriangular([
            I               -temp0 * S
            zeros(1, p_p)   I
        ])

        idx_p′ = [idx_p; setdiff(idx_c, idx_p)]


        βₚ[idx_p]..., u₁ = transformation \ βₜ[idx_p′]

        @assert βₚ[idx_p] ≈ temp0 * X₂ * βₜ[idx_c]

        # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

        # compute proposal density
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)
        temp = inv(S'* S - S' * X₁ * temp0 * S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

    end


    return βₚ

end

function logpdf_beta(d::BetaForsterProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)

    # @show d, beta_p, beta_c, gamma_p, gamma_c

    βₚ = proposal.β
    γₚ = proposal.γ
    βₜ = parameters.β
    γₜ = parameters.γ

    idx_c = findall(isone, γₜ)
    idx_p = findall(isone, γₚ)
    p_c = length(idx_c)
    p_p = length(idx_p)

    # @assert p_c < p_p
    β_star = d.β_star
    σ²_star = d.σ²_star

    X = ancillary.data.X
    # beta_p = zeros(length(beta_c))
    η_star = X * β_star

    if p_c < p_p # add move

        X₁ = @view X[:, idx_c]
        X₂ = @view X[:, idx_p]
        S  = @view X[:, setdiff(idx_p, idx_c)]

        # note: this is written down to match the equations closely, not to be efficient.
        inv_XTX = inv(Symmetric(X₁' * X₁))
        inv_XTX_X₁S = inv_XTX * (X₁' * S)
        # temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)

        # temp = inv(S'* S - S' * X₁ * temp0 * S)
        temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star

        # μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))

        # u₁ = rand(MvNormal(μ₁, Σ₁))

        # transformation = [
        #     I               -temp0 * S
        #     zeros(1, p_c)   I
        # ]
        transformation = [
            I               -inv_XTX_X₁S
            zeros(1, p_c)   I
        ]

        # idx_p′ reorders so that u₁ comes on the correct spot
        idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
        # beta_p[idx_p′] = transformation * [beta_c[idx_c]; u₁]
        # u₁ = last(transformation \ beta_p[idx_p′])

        if length(idx_p′) == 1
            u₁ = transformation \ βₚ[idx_p′]
        else
            _..., u₁ = transformation \ βₚ[idx_p′]
        end

        # transformation \ beta_p[idx_p′] ≈ [beta_c[idx_c]; u₁] # invertible

        # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        # if isone(length(u₁))
            # lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
        # else
        # @show μ₁, Σ₁, u₁
        if u₁ isa AbstractVector
            lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
        else
            lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        end
        # @show MvNormal(μ₁, Σ₁), lpdf_p
        # logpdf(MvNormal(μ₁, Σ₁), u₁)
        # end

    else # delete move

        # issubset(idx_c, idx_p) &&
        return zero(eltype(βₜ))
#=
        X₁ = @view X[:, idx_p]
        X₂ = @view X[:, idx_c]
        S  = @view X[:, setdiff(idx_c, idx_p)]

        inv_XTX = inv(Symmetric(X₁' * X₁))
        inv_XTX_X₁S = inv_XTX * (X₁' * S)
        transformation = UnitUpperTriangular([
            I               -inv_XTX_X₁S
            zeros(1, p_p)   I
        ])

        # temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
        # transformation = UnitUpperTriangular([
        #     I               -temp0 * S
        #     zeros(1, p_p)   I
        # ])

        idx_p′ = [idx_p; setdiff(idx_c, idx_p)]

        if length(idx_p′) == 1
            u₁ = transformation \ βₜ[idx_p′]
        else
            _..., u₁ = transformation \ βₜ[idx_p′]
        end
        # _, u₁ = transformation \ beta_c[idx_p′]
        # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

        # compute proposal density
        # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
        # temp = inv(S' * (I - P₁) * S)
        temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)

        Σ₁ = temp * σ²_star
        # μ₁ = temp * S' * (I - P₁) * η_star
        μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))

        # if isone(length(u₁))
        #     lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
        # else
        # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        # @show μ₁, Σ₁, u₁
        if u₁ isa AbstractVector
            lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
        else
            lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
        end
        =#
        # end

    end

    return lpdf_p

end

=#

# function rand_beta(d::BetaForsterProposal, beta_c::AbstractVector, gamma_p::AbstractVector, gamma_c::AbstractVector,
#             data,
#             args...
#     )

#     # TODO: a delete move should really put the beta_p entry to zero! verify this!

#     # @assert congruent_gamma_and_beta(gamma_c, beta_c)

#     idx_c = findall(isone, gamma_c)
#     idx_p = findall(isone, gamma_p)
#     p_c = length(idx_c)
#     p_p = length(idx_p)

#     # @show d, beta_c, gamma_p, gamma_c
#     # @assert !(p_c < p_p)# || p_c <= 1)

#     β_star = d.β_star
#     σ²_star = d.σ²_star

#     X = data.X
#     beta_p = zeros(length(beta_c))
#     η_star = X * β_star

#     if p_c < p_p # add move

#         X₁ = @view X[:, idx_c]
#         X₂ = @view X[:, idx_p]
#         S  = @view X[:, setdiff(idx_p, idx_c)]

#         # note: this is written down to match the equations closely, not to be efficient.
#         temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
#         # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
#         # temp = inv(S' * (I - P₁) * S)

#         temp = inv(S'* S - S' * X₁ * temp0 * S)

#         Σ₁ = temp * σ²_star
#         # μ₁ = temp * S' * (I - P₁) * η_star

#         μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

#         # @show MvNormal(μ₁, Σ₁)
#         u₁ = rand(MvNormal(μ₁, Σ₁))

#         transformation = [
#             I               -temp0 * S
#             zeros(1, p_c)   I
#         ]

#         # idx_p′ reorders so that u₁ comes on the correct spot
#         idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
#         beta_p[idx_p′] = transformation * [beta_c[idx_c]; u₁]

#         β₂⁽¹⁾ = beta_p[idx_c]
#         β₂⁽²⁾ = beta_p[setdiff(idx_p, idx_c)]
#         @assert beta_c[idx_c] ≈ β₂⁽¹⁾ + temp0 * S * β₂⁽²⁾

#         # transformation \ beta_p[idx_p′] ≈ [beta_c[idx_c]; u₁] # invertible

#         # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         # if isone(length(u₁))
#             # lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
#         # else
#         # @show μ₁, Σ₁, u₁

#         lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
#         # logpdf(MvNormal(μ₁, Σ₁), u₁)
#         # end

#     else # delete move

#         X₁ = @view X[:, idx_p]
#         X₂ = @view X[:, idx_c]
#         S  = @view X[:, setdiff(idx_c, idx_p)]

#         temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
#         transformation = UnitUpperTriangular([
#             I               -temp0 * S
#             zeros(1, p_p)   I
#         ])

#         idx_p′ = [idx_p; setdiff(idx_c, idx_p)]


#         beta_p[idx_p]..., u₁ = transformation \ beta_c[idx_p′]

#         @assert beta_p[idx_p] ≈ temp0 * X₂ * beta_c[idx_c]

#         # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

#         # compute proposal density
#         # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
#         # temp = inv(S' * (I - P₁) * S)
#         temp = inv(S'* S - S' * X₁ * temp0 * S)

#         Σ₁ = temp * σ²_star
#         # μ₁ = temp * S' * (I - P₁) * η_star
#         μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)

#         # if isone(length(u₁))
#         #     lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
#         # else
#         # @show μ₁, Σ₁, u₁
#         lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         # end

#     end

#     # if !congruent_gamma_and_beta(gamma_p, beta_p)
#     #     @show d, beta_p, beta_c, gamma_p, gamma_c
#     #     @assert false
#     # end

#     # not sure this will work with swap moves
#     # d.lpdf_proposal = first(lpdf_p)

#     return beta_p

# end

# function logpdf_beta(d::BetaForsterProposal, beta_p, beta_c, gamma_p, gamma_c, data,
#     # data, parameters, hyperparameters, cache
#     args...
# )

#     # @show d, beta_p, beta_c, gamma_p, gamma_c

#     idx_c = findall(isone, gamma_c)
#     idx_p = findall(isone, gamma_p)
#     p_c = length(idx_c)
#     p_p = length(idx_p)

#     # @assert p_c < p_p
#     β_star = d.β_star
#     σ²_star = d.σ²_star

#     X = data.X
#     # beta_p = zeros(length(beta_c))
#     η_star = X * β_star

#     if p_c < p_p # add move

#         X₁ = @view X[:, idx_c]
#         X₂ = @view X[:, idx_p]
#         S  = @view X[:, setdiff(idx_p, idx_c)]

#         # note: this is written down to match the equations closely, not to be efficient.
#         inv_XTX = inv(Symmetric(X₁' * X₁))
#         inv_XTX_X₁S = inv_XTX * (X₁' * S)
#         # temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
#         # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
#         # temp = inv(S' * (I - P₁) * S)

#         # temp = inv(S'* S - S' * X₁ * temp0 * S)
#         temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)

#         Σ₁ = temp * σ²_star
#         # μ₁ = temp * S' * (I - P₁) * η_star

#         # μ₁ = temp * S' * η_star - temp * (S' * X₁) * (temp0 * η_star)
#         μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))

#         # u₁ = rand(MvNormal(μ₁, Σ₁))

#         # transformation = [
#         #     I               -temp0 * S
#         #     zeros(1, p_c)   I
#         # ]
#         transformation = [
#             I               -inv_XTX_X₁S
#             zeros(1, p_c)   I
#         ]

#         # idx_p′ reorders so that u₁ comes on the correct spot
#         idx_p′ = [idx_c; setdiff(idx_p, idx_c)]
#         # beta_p[idx_p′] = transformation * [beta_c[idx_c]; u₁]
#         # u₁ = last(transformation \ beta_p[idx_p′])

#         if length(idx_p′) == 1
#             u₁ = transformation \ beta_p[idx_p′]
#         else
#             _..., u₁ = transformation \ beta_p[idx_p′]
#         end

#         # transformation \ beta_p[idx_p′] ≈ [beta_c[idx_c]; u₁] # invertible

#         # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         # if isone(length(u₁))
#             # lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
#         # else
#         # @show μ₁, Σ₁, u₁
#         if u₁ isa AbstractVector
#             lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
#         else
#             lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         end
#         # @show MvNormal(μ₁, Σ₁), lpdf_p
#         # logpdf(MvNormal(μ₁, Σ₁), u₁)
#         # end

#     else # delete move

#         # issubset(idx_c, idx_p) &&
#         return zero(eltype(beta_c))

#         X₁ = @view X[:, idx_p]
#         X₂ = @view X[:, idx_c]
#         S  = @view X[:, setdiff(idx_c, idx_p)]

#         inv_XTX = inv(Symmetric(X₁' * X₁))
#         inv_XTX_X₁S = inv_XTX * (X₁' * S)
#         transformation = UnitUpperTriangular([
#             I               -inv_XTX_X₁S
#             zeros(1, p_p)   I
#         ])

#         # temp0 = inv(Symmetric(X₁' * X₁)) * X₁'
#         # transformation = UnitUpperTriangular([
#         #     I               -temp0 * S
#         #     zeros(1, p_p)   I
#         # ])

#         idx_p′ = [idx_p; setdiff(idx_c, idx_p)]

#         if length(idx_p′) == 1
#             u₁ = transformation \ beta_c[idx_p′]
#         else
#             _..., u₁ = transformation \ beta_c[idx_p′]
#         end
#         # _, u₁ = transformation \ beta_c[idx_p′]
#         # beta_c[idx_p′] ≈ transformation * [beta_p[idx_p]; u₁] # invertible

#         # compute proposal density
#         # P₁ = X₁ * temp0#inv(Symmetric(X₁' * X₁)) * X₁'
#         # temp = inv(S' * (I - P₁) * S)
#         temp = inv(S'* S - S' * X₁ * inv_XTX_X₁S)

#         Σ₁ = temp * σ²_star
#         # μ₁ = temp * S' * (I - P₁) * η_star
#         μ₁ = temp * S' * η_star - temp * (S' * X₁) * (inv_XTX * (X₁' * η_star))

#         # if isone(length(u₁))
#         #     lpdf_p = logpdf(Normal(μ₁[1], sqrt(Σ₁[1])), u₁)
#         # else
#         # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         # lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         # @show μ₁, Σ₁, u₁
#         if u₁ isa AbstractVector
#             lpdf_p = logpdf(MvNormal(μ₁, Σ₁), u₁)
#         else
#             lpdf_p = logpdf(MvNormal(μ₁, Σ₁), [u₁])
#         end
#         # end

#     end

#     return lpdf_p

# end



#=
struct BetaRWNormalProposal <: AbstractBetaRWNormalProposal
    σ::Vector{Float64}
end
=#
#=
function rand_beta!(proposal::JZSParameters, d::BetaStdNormalProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    idx = findall(parameters.γ .!= proposal.γ)
    rand_beta_idx!(proposal, d, parameters, i, ancillary)
end
function rand_beta_idx!(proposal::JZSParameters, d::BetaStdNormalProposal, parameters::JZSParameters, idx::Integer, ancillary::AncillaryData)
    proposal.β[idx] = isone(proposal.γ[idx]) ? randn() : zero(eltype(beta_p))
    return proposal.β
end
function rand_beta_idx(proposal::JZSParameters, d::BetaStdNormalProposal, parameters::JZSParameters, idx::Integer, ancillary::AncillaryData)
    βₚ = proposal.β
    γₚ = proposal.γ
    for i in idx
        βₚ = isone(γₚ[i]) ? randn() : zero(eltype(βₚ))
    end
    return βₚ
end
=#
#=
function logpdf_beta(d::BetaStdNormalProposal, beta_p::AbstractVector, beta_c::AbstractVector, gamma_p::AbstractVector, gamma_c::AbstractVector, args...)
    idx         = findall(gamma_p .!= gamma_c .&& isone.(gamma_p))
    return logpdf_beta_idx(d, beta_p, beta_c, idx)
end
function logpdf_beta_idx(::BetaStdNormalProposal, beta_p::AbstractVector, beta_c::AbstractVector, idx::Union{Int, AbstractVector})
    return sum(x -> logpdf(Normal(), x), @view beta_p[idx]; init = zero(eltype(beta_p)))
end
=#
#=
function logpdf_beta(d::BetaStdNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)
    γₚ = proposal.γ
    γₜ = parameters.γ
    idx         = findall(γₚ .!= γₜ .&& isone.(γₚ))
    return logpdf_beta_idx(d, proposal, parameters, ancillary, idx)
end
function logpdf_beta_idx(::BetaStdNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData, idx::Union{Int, AbstractVector})
    βₚ = proposal.β
    return sum(x -> logpdf(Normal(), x), @view βₚ[idx]; init = zero(eltype(βₚ)))
end
=#

#=
struct BetaAdaptiveRWNormalProposal <: AbstractBetaRWNormalProposal
    σ::Vector{Float64}
    warmup1::Int
    warmup2::Int
end
BetaAdaptiveRWNormalProposal(P::Integer, warmup1::Integer, warmup2::Integer) = BetaAdaptiveRWNormalProposal(ones(P), warmup1, warmup2)

to_dist(d::BetaAdaptiveRWNormalProposal, βₜ, i) = Normal(βₜ[i], d.σ[i])
to_dist( ::BetaStdNormalProposal, βₜ, i)        = Normal(0,          1)

function rand_beta!(proposal::JZSParameters, d::AbstractBetaRWNormalProposal, parameters::JZSParameters, i::Integer, ancillary::AncillaryData)
    idx = findall(parameters.γ .!= proposal.γ) # TODO: always allocates!
    rand_beta_idx!(proposal, d, parameters, idx, ancillary)
end
function rand_beta_idx!(proposal::JZSParameters, d::AbstractBetaRWNormalProposal, parameters::JZSParameters, idx::Integer, ancillary::AncillaryData)
    proposal.β[idx] = isone(proposal.γ[idx]) ? rand(to_dist(d, parameters.β, idx)) : zero(eltype(beta_p))
    return proposal.β
end
function rand_beta_idx!(proposal::JZSParameters, d::AbstractBetaRWNormalProposal, parameters::JZSParameters, idx::Vector{<:Integer}, ancillary::AncillaryData)
    foreach(i -> rand_beta_idx!(proposal, d, parameters, i, ancillary), idx)
    return βₚ
end

function logpdf_beta(d::AbstractBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData)
    γₚ  = proposal.γ
    γₜ  = parameters.γ
    idx = findall(γₚ .!= γₜ .&& isone.(γₚ))
    return logpdf_beta_idx(d, proposal, parameters, ancillary, idx)
end
function logpdf_beta_idx(::AbstractBetaRWNormalProposal, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData, idx::Union{Int, AbstractVector})
    βₚ = proposal.β
    isempty(idx) && return zero(eltype(βₚ))
    return sum(i -> logpdf(to_dist(d, parameters.β, i), βₚ[i]), idx)
end


struct BetaRWNormalProposal <: AbstractBetaRWNormalProposal
    σ::Vector{Float64}
end
function rand_beta!(proposal::JZSParameters, d::AbstractBetaRWNormalProposal, parameters::JZSParameters, ancillary::AncillaryData, idx::Union{Int, AbstractVector})
    idx = findall(parameters.γ .!= proposal.γ)
    rand_beta_idx!(proposal, d, parameters, i, ancillary)

end
function rand_beta_idx(d::AbstractBetaRWNormalProposal, beta_c::AbstractVector, gamma_p::AbstractVector, idx::Union{AbstractVector, Int})

    beta_p = copy(beta_c)
    for i in idx
        # gamma_p[i] is 0 or 1, so either a random normal variate or 0.
        if isone(gamma_p[i])
            beta_p[i] = rand(Normal(beta_c[i], d.σ[i]))
        else
            beta_p[i] = zero(eltype(beta_p))
        end
        # beta_p[i] = gamma_p[i] * (beta_c[i] + d.σ[i] * randn())
    end
    return beta_p

end

function rand_beta(d::AbstractBetaRWNormalProposal, beta_c::AbstractVector, gamma_p::AbstractVector, gamma_c::AbstractVector, args...)

    idx = findall(gamma_c .!= gamma_p)
    return rand_beta_idx(d, beta_c, gamma_p, idx)

end
function rand_beta_idx(d::AbstractBetaRWNormalProposal, beta_c::AbstractVector, gamma_p::AbstractVector, idx::Union{AbstractVector, Int})

    beta_p = copy(beta_c)
    for i in idx
        # gamma_p[i] is 0 or 1, so either a random normal variate or 0.
        if isone(gamma_p[i])
            beta_p[i] = rand(Normal(beta_c[i], d.σ[i]))
        else
            beta_p[i] = zero(eltype(beta_p))
        end
        # beta_p[i] = gamma_p[i] * (beta_c[i] + d.σ[i] * randn())
    end
    return beta_p

end

function logpdf_beta(d::AbstractBetaRWNormalProposal, beta_p, beta_c, gamma_p, gamma_c, args...)
    idx = findall(gamma_c .!= gamma_p .&& isone.(gamma_p))
    return logpdf_beta_idx(d, beta_p, beta_c, idx)
end

function logpdf_beta_idx(d::AbstractBetaRWNormalProposal, beta_p, beta_c, idx)
    return sum(logpdf(Normal(beta_c[i], d.σ[i]), beta_p[i]) for i in idx; init = zero(eltype(beta_p)))
end

=#

# function congruent_gamma_and_beta(gamma, beta)
#     length(gamma) == length(beta) && all(
#         ( iszero(gamma[i]) && abs(beta[i]) <= 1e-6) ||
#         (!iszero(gamma[i]) && abs(beta[i]) > 1e-6)
#         for i in eachindex(gamma)
#     )
# end

#=
get_chol_of_invXTX_and_invXTX(γᵢ::Vector{Int}, X::AbstractMatrix{Float64}, cache::Dict{Vector{Int}, Tuple{Matrix{Float64}, LinearAlgebra.LowerTriangular{Float64, Matrix{Float64}}}}) = begin

    if length(cache) < 100_000
        get!(cache, copy(γᵢ)) do
            compute_chol_of_invXTX_and_invXTX(γᵢ, X)
        end
    else
        get(cache, γᵢ) do
            compute_chol_of_invXTX_and_invXTX(γᵢ, X)
        end
    end
end
=#


#endregion


#region abstract moms & ssvs
struct MOMS2{T<:AbstractGammaProposal, U<:AbstractBetaProposal} <: AbstractBVS
    proposal_gamma::T
    proposal_beta::U
end
MOMS2() = MOMS2(GammaDeterministicProposal(), BetaStdNormalProposal())
MOMS2(d::AbstractGammaProposal) = MOMS2(d, BetaStdNormalProposal())
MOMS2(d::AbstractBetaProposal) = MOMS2(GammaDeterministicProposal(), d)

function rand_ssvs!(
    m::MOMS2, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData, iter::Integer,
    skip_within_move::Bool = false, within_move_from_fc::Bool = false, prior_only::Bool = false,
    within_move_from_fc_during_warmup::Bool = false, currently_warmup::Bool = false
    )

    is_full_conditional = false#hyperparameters.full_conditional

    proposal.μ = parameters.μ
    proposal.g = parameters.g
    proposal.σ = parameters.σ

    d_gamma = m.proposal_gamma
    d_beta  = m.proposal_beta

    # γₜ = parameters.γ
    # βₜ  = parameters.β

    # TODO: allocate gamma_c & gamma_p once and modify in place!
    # Infiltrator.@infiltrate
    # iter % 10_000 == 0 && (@show iter, (!(d_beta isa BetaAdaptiveRWNormalProposal) || iter > d_beta.warmup2))
    if !(d_beta isa BetaAdaptiveRWNormalProposal) || iter > d_beta.warmup2

        for i in eachindex(parameters.β)

            # Infiltrator.@infiltrate all(iszero, gamma_c)
            rand_gamma!(proposal, d_gamma, parameters, i, ancillary)
            rand_beta!( proposal, d_beta,  parameters, i, ancillary)
            # gamma_p = rand_gamma(d_gamma,                 gamma_c, i, data, parameters, hyperparameters, cache)
            # beta_p  = rand_beta( d_beta, beta_c, gamma_p, gamma_c,    data, parameters, hyperparameters, cache)

            if is_full_conditional
                @assert false
                # γₜ = gamma_p
                # βₜ  = beta_p
            else

                # sample_from_fc = false
                # if within_move_from_fc
                #     if within_move_from_fc_during_warmup
                #         sample_from_fc = true
                #     elseif !currently_warmup
                #         sample_from_fc = true
                #     end
                # end
                # if sample_from_fc && d_beta isa BetaAdaptiveRWNormalProposal
                # #     dist_fc = get_fc_β(parameters, ancillary, m)
                # #     log_proposal_prob_beta_c = Distributions.logpdf(dist_fc, parameters.β)
                # # else
                # #     # Standard case: Current parameters came from a previous RW step
                # #     log_proposal_prob_beta_c = logpdf_beta(d_beta, parameters, proposal, ancillary)
                # # end
                #     logpdf_fc_scalar

                #     if proposal.γ[i] == 1 # If we are proposing to have it in the model
                #         dist = logpdf_fc_scalar(proposal, i, ancillary, m)
                #         proposal.β[i] = rand(dist)
                #         log_proposal_prob_beta_p = logpdf(dist, proposal.β[i])
                #     else
                #         log_proposal_prob_beta_p = 0.0 # Variable is 0, prob is 1 (log 0) handled by RJMCMC logic usually
                #     end

                #     # 2. Calculate Conditional PDF for the CURRENT value
                #     if parameters.γ[i] == 1
                #         dist = logpdf_fc_scalar(parameters, i, ancillary, m)
                #         log_proposal_prob_beta_c = logpdf(dist, parameters.β[i])
                #     else
                #         log_proposal_prob_beta_c = 0.0
                #     end

                # if within_move_from_fc && d_beta isa BetaAdaptiveRWNormalProposal
                #     # Full conditional proposal for the PROPOSED value
                #     dist_fc = get_fc_β(proposal, ancillary, m)
                #     log_proposal_prob_beta_p = Distributions.logpdf(dist_fc, proposal.β)

                # else
                #     # Standard case: Current parameters came from a previous RW step
                #     dist_fc = get_fc_β(parameters, ancillary, m)
                #     log_proposal_prob_beta_c = Distributions.logpdf(dist_fc, parameters.β)
                # end
                # else

                # log_proposal_prob_beta_p = logpdf_beta(d_beta, proposal, parameters, ancillary)
                # log_proposal_prob_beta_c = logpdf_beta(d_beta, parameters, proposal, ancillary)
                # end

                log_proposal_prob_gamma_p = logpdf_gamma(d_gamma, proposal, parameters, i, ancillary)
                log_proposal_prob_gamma_c = logpdf_gamma(d_gamma, parameters, proposal, i, ancillary)

                log_proposal_prob_beta_p = logpdf_beta(d_beta, proposal, parameters, ancillary)
                log_proposal_prob_beta_c = logpdf_beta(d_beta, parameters, proposal, ancillary)

                log_prior_prob_beta_p = dprior_beta_suffstats(proposal,   ancillary, m)
                log_prior_prob_beta_c = dprior_beta_suffstats(parameters, ancillary, m)

                if d_gamma isa GammaDeterministicProposal
                    idx = findall(parameters.γ .!= proposal.γ)
                    if isone(length(idx))
                        @assert idx[1] == i
                        if isone(proposal.γ[i])
                            @assert iszero(log_proposal_prob_gamma_c)
                        else
                            @assert iszero(log_proposal_prob_gamma_p)
                        end
                    end
                end
                # log_prior_prob_beta_p = dprior_beta(proposal,   ancillary)
                # log_prior_prob_beta_c = dprior_beta(parameters, ancillary)

                # log_proposal_prob_gamma_p = logpdf_gamma(d_gamma, gamma_p, gamma_c, data, parameters, hyperparameters, cache)
                # log_proposal_prob_gamma_c = logpdf_gamma(d_gamma, gamma_c, gamma_p, data, parameters, hyperparameters, cache)

                # log_proposal_prob_beta_p = logpdf_beta(d_beta, beta_p, beta_c, gamma_p, gamma_c, data, parameters, hyperparameters, cache)
                # log_proposal_prob_beta_c = logpdf_beta(d_beta, beta_c, beta_p, gamma_c, gamma_p, data, parameters, hyperparameters, cache)

                # log_prior_prob_beta_p = dprior_beta(beta_p, gamma_p, data, parameters, hyperparameters, cache)
                # log_prior_prob_beta_c = dprior_beta(beta_c, gamma_c, data, parameters, hyperparameters, cache)

                # loglikelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta(data, parameters.μ, beta_p, beta_c, parameters.σ)
                # loglikelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta_suffstats(ancillary, beta_p, beta_c, parameters.σ)
                log_likelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta_suffstats(ancillary, proposal.β, parameters.β, parameters.σ)

                log_prior_ratio    = log_prior_prob_beta_p - log_prior_prob_beta_c
                log_proposal_ratio = log_proposal_prob_beta_c - log_proposal_prob_beta_p + log_proposal_prob_gamma_c - log_proposal_prob_gamma_p

                log_acceptance = log_likelihood_ratio + log_prior_ratio + log_proposal_ratio

                if log_acceptance > zero(log_acceptance) || log(rand(ancillary.rng)) <= log_acceptance
                    # could be optimized because only a few entries are updated for most proposals?
                    copyto!(parameters.γ, proposal.γ)
                    copyto!(parameters.β, proposal.β)
                else
                    copyto!(proposal.γ, parameters.γ)
                    copyto!(proposal.β, parameters.β)
                end

                # maybe_adapt!(d_beta, log_acceptance, i, iter)

            end
        end
    end

    if !skip_within_move


        sample_from_fc = false
        if within_move_from_fc
            if within_move_from_fc_during_warmup
                sample_from_fc = true
            elseif !currently_warmup
                sample_from_fc = true
            end
        end
        # if iter % 10_000 == 0 && iter < 1_000_000
        #     @info "Completed iteration $iter of within-model moves for β"
        #     @show within_move_from_fc, within_move_from_fc_during_warmup, currently_warmup
        #     @show sample_from_fc
        #     # @show within_move_from_fc && (within_move_from_fc_during_warmup || !currently_warmup)
        #     # it = Iterators.product(fill(false:true, 3)...)
        #     # map(it) do (fc_during_warmup, currently_warmup, within_move_from_fc)
        #     #     @show within_move_from_fc, fc_during_warmup, currently_warmup,
        #     #         within_move_from_fc && (fc_during_warmup || !currently_warmup)
        #     # end;

        # end

        if sample_from_fc
            # βₜ .=
            # iter % 10_000 == 0 && @show "iteration $iter, Sampling β from full conditional. γ = $(parameters.γ), β = $(parameters.β)"


            # rand_fc_β!(proposal, ancillary, m)
            dβ = get_fc_β(parameters, ancillary, m)
            Distributions.rand!(ancillary.rng, dβ, parameters.β)
            copyto!(proposal.β, parameters.β)

            # Distributions.rand!(dβ, proposal.β)
            # log_proposal_prob_beta_p = logpdf(dβ, proposal.β)
            # log_proposal_prob_beta_c = logpdf(get_fc_β(proposal, ancillary, m), parameters.β)

            # log_prior_prob_beta_p = dprior_beta_suffstats(proposal,   ancillary, m)
            # log_prior_prob_beta_c = dprior_beta_suffstats(parameters, ancillary, m)

            # loglikelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta_suffstats(ancillary, proposal.β, parameters.β, parameters.σ)

            # logprior_ratio    = log_prior_prob_beta_p - log_prior_prob_beta_c
            # logproposal_ratio = log_proposal_prob_beta_p - log_proposal_prob_beta_c

            # log_acceptance = loglikelihood_ratio + logprior_ratio - logproposal_ratio

            # iter % 10_000 == 0 && @show "iteration $iter, Sampling β from full conditional. log_acceptance = $(log_acceptance)"

            # if log_acceptance > zero(log_acceptance) || log(rand()) <= log_acceptance
            #     copyto!(parameters.β, proposal.β)
            #     else
            #     copyto!(proposal.β, parameters.β)
            # end

            @assert all(iszero(parameters.β[i]) for i in eachindex(parameters.β) if iszero(parameters.γ[i]))
            # iter % 10_000 == 0 && @show "γ = $(parameters.γ), β = $(parameters.β)"

        else
        # @assert false
            for i in eachindex(parameters.γ)
                if isone(parameters.γ[i])

                    rand_beta_idx!(proposal, d_beta, parameters, i, ancillary)

                    log_proposal_prob_beta_p = logpdf_beta_idx(d_beta, proposal, parameters, ancillary, i)
                    log_proposal_prob_beta_c = logpdf_beta_idx(d_beta, parameters, proposal, ancillary, i)

                    log_prior_prob_beta_p = dprior_beta_suffstats(proposal,   ancillary, m)
                    log_prior_prob_beta_c = dprior_beta_suffstats(parameters, ancillary, m)

                    # loglikelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta(data, parameters.μ, beta_p, beta_c, parameters.σ)
                    loglikelihood_ratio = prior_only ? 0.0 : loglikelihood_ratio_beta_suffstats(ancillary, proposal.β, parameters.β, parameters.σ)

                    logprior_ratio    = log_prior_prob_beta_p - log_prior_prob_beta_c
                    logproposal_ratio = log_proposal_prob_beta_p - log_proposal_prob_beta_c

                    log_acceptance = loglikelihood_ratio + logprior_ratio - logproposal_ratio

                    if log_acceptance > zero(log_acceptance) || log(rand(ancillary.rng)) <= log_acceptance
                        # could be optimized because only a few entries are updated for most proposals?
                        copyto!(parameters.β, proposal.β)
                    else
                        copyto!(proposal.β, parameters.β)
                    end

                    maybe_adapt!(d_beta, log_acceptance, i, iter)

                end
            end
        end
    end

    return proposal
end

# what about taking the stuff below to the next level?
# they could be distributions with rand and logpdf methods?
# for γ we don't need a specific type though
abstract type AbstractβPrior end
abstract type AbstractβSSVSPrior end
struct β_JZS_Prior        <: AbstractβPrior end
struct β_JZS_SSVS_Prior   <: AbstractβSSVSPrior end
struct β_Indep_SSVS_Prior <: AbstractβSSVSPrior end

function dprior_beta_suffstats(::β_JZS_Prior, parameters, ancillary, m, use_cache)
    dprior_beta_suffstats(parameters, ancillary, m, true)
end
function dprior_beta_suffstats(::β_JZS_SSVS_Prior, parameters, ancillary, m, use_cache)
    dprior_beta_suffstats(parameters, ancillary, m, true)
end

struct SSVS_Independent{T, U} <: AbstractContinuousSS
    σ_slab ::T
    σ_spike::U
    v::Vector{Float64}
end
SSVS_Independent(p::Integer, σ_slab::Real, σ_spike::Real) = SSVS_Independent(fill(σ_slab, p), fill(σ_spike, p), Vector{Float64}(undef, p))

function dprior_beta_suffstats(parameters::JZSParameters, ::AncillaryData, m::SSVS_Independent, ::Bool)
    update_v!(m, parameters)
    sum(i -> Distributions.logpdf(Distributions.Normal(0, m.v[i]), parameters.β[i]),
        eachindex(parameters.β); init = zero(eltype(parameters.β))
    )
end


struct SSVS{T, U} <: AbstractContinuousSS
    σ_slab ::T
    σ_spike::U
    v::Vector{Float64}
end
SSVS(p::Integer, σ_slab::Real, σ_spike::Real) = SSVS(fill(σ_slab, p), fill(σ_spike, p), Vector{Float64}(undef, p))

function rand_ssvs!(
        m::AbstractContinuousSS, proposal::JZSParameters, parameters::JZSParameters, ancillary::AncillaryData, it::Integer,
        skip_within_move::Bool = false, within_move_from_fc::Bool = false, prior_only::Bool = false,
        # unused but for consistency with other rand_ssvs! method
        within_move_from_fc_during_warmup::Bool = false, currently_warmup::Bool = false
    )

    # TODO: can do this with P + 1 prior evaluations instead of 2P
    γₜ = parameters.γ
    for i in eachindex(γₜ)

        γₜ[i] = 1
        m.v[i] = m.σ_slab[i]
        log_γᵢ_is_one  = dprior_beta_suffstats(parameters, ancillary, m, true)
        γₜ[i] = 0
        m.v[i] = m.σ_spike[i]
        log_γᵢ_is_zero = dprior_beta_suffstats(parameters, ancillary, m, true)

        prob_1 = clamp(exp(-LogExpFunctions.log1pexp(log_γᵢ_is_zero - log_γᵢ_is_one)), 0, 1)
        γₜ[i] = rand(ancillary.rng, Distributions.Bernoulli(prob_1))
        # if it > 1000
        #     @show parameters.β[i], prob_1, γₜ[i]
        # end
        # γₜ[i] = rand(Distributions.BernoulliLogit(log_γᵢ_is_one - log_γᵢ_is_zero))
        if isone(γₜ[i])
            m.v[i] = m.σ_slab[i]
        end
    end


    rand_fc_β!(parameters, ancillary, m)

    # if it > 1000
    #     @show parameters.γ, parameters.β
    #     @assert it < 1005
    # end

end

update_v!(m::AbstractContinuousSS, parameters::JZSParameters) = begin
    for i in eachindex(parameters.γ)
        m.v[i] = iszero(parameters.γ[i]) ? m.σ_spike[i] : m.σ_slab[i]
    end
end
get_D(::MOMS2, parameters::JZSParameters) = I
function get_D(m::AbstractContinuousSS, parameters::JZSParameters)
    update_v!(m, parameters)
    v = m.v
    # could also do this once after updating? this is safer though
    # for i in eachindex(γ)
    #     v[i] = iszero(γ[i]) ? m.σ_spike[i] : m.σ_slab[i]
    # end
    return LinearAlgebra.Diagonal(v)
end
maybe_lmul!(::AbstractBVS, ::JZSParameters, L::AbstractVecOrMat) = L
maybe_lmul!(m::AbstractContinuousSS, parameters::JZSParameters, L::AbstractVecOrMat) = LinearAlgebra.lmul!(get_D(m, parameters), L)
maybe_ldiv!(::AbstractBVS, ::JZSParameters, L::AbstractVecOrMat) = L
maybe_ldiv!(m::AbstractContinuousSS, parameters::JZSParameters, L::AbstractVecOrMat) = LinearAlgebra.ldiv!(get_D(m, parameters), L)

get_p_γ(::AbstractBVS, parameters::JZSParameters) = sum(parameters.γ)
get_p_γ(::AbstractContinuousSS,  parameters::JZSParameters) = length(parameters.γ)

#endregion

#region full conditionals

function get_fc_μ(parameters, ancillary::AncillaryData, ::AbstractBVS)
    n              = ancillary.suffstats.n
    mean_intercept = ancillary.suffstats.ȳ
    sd_intercept   = parameters.σ / sqrt(n)
    return Distributions.Normal(mean_intercept, sd_intercept)
end

function get_fc_σ²(parameters, ancillary::AncillaryData, m::AbstractBVS)

    # μ = parameters.μ
    μ = parameters.μ
    β = parameters.β
    g = parameters.g

    z = ancillary.cache.z
    (; n, ȳ, Syy, Sxy, chol_Sxx_full) = ancillary.suffstats

    # chol_XTX_full = ancillary.suffstats.chol_XTX_full
    # n = ancillary.suffstats.n

    # p = size(chol_XTX_full, 2)
    # alpha_inverse_gamma = (n + p) / 2

    # temp0 = β' * chol_XTX_full
    # val2  = sum(abs2, temp0) / (n * g

    # n = ancillary.suffstats.n

    # p = size(X, 2)

    p_γ = get_p_γ(m, parameters)

    # alpha_inverse_gamma = (n + p) / 2
    alpha_inverse_gamma = (n + p_γ) / 2# - 1

    # X, y = ancillary.data.X, ancillary.data.y
    # temp0 = X * β
    # temp1 = y .- μ .- X * β

    LinearAlgebra.mul!(z, chol_Sxx_full', β)

    v1 = sum(abs2, z)
    # @assert n * v1 ≈ β' * X' * X * β

    v2 = Syy - 2 * LinearAlgebra.dot(Sxy, β) + v1 + abs2(ȳ - μ)
    # @assert n * v2 ≈ sum(abs2, temp1) ≈ (y .- μ .- X * β)' * (y .- μ .- X * β)

    if m isa MOMS2
        v3 = v1
        # @assert n * v3 ≈ β' * X' * X * β  #(for moms/ rjmcmc)
    elseif m isa SSVS
        # D = get_D(m, parameters)
        copyto!(z, β)
        # mul!(z, inv(D), β) # z ≈ inv(D) * β
        maybe_ldiv!(m, parameters, z)
        LinearAlgebra.lmul!(chol_Sxx_full', z) #

        # @assert z ≈ chol_Sxx_full' * inv(D) * β
        # @show z ≈ chol_Sxx_full' * inv(D) * β
        v3 = sum(abs2, z)
        # @assert n * v3 ≈ β' * inv(D) * X' * X * inv(D) * β     #(for ssvs)
    elseif m isa SSVS_Independent

        # g is sampled from the prior/ no dependency between σ and the prior on β
        v3 = zero(v1)
    else
        @assert false "Unknown model type: $(typeof(m))"
    end

    # beta_inverse_gamma = 1/2 * (sum(abs2, temp1) + sum(abs2, temp0) / g)
    # @assert beta_inverse_gamma ≈ n * (v1 / g + v2) / 2
    beta_inverse_gamma = n * (v3 / g + v2) / 2

    return Distributions.InverseGamma(alpha_inverse_gamma, beta_inverse_gamma)
end

function get_fc_g(parameters, ancillary::AncillaryData, m::AbstractBVS)

    # y, X = ancillary.data.y, ancillary.data.X
    σ, β = parameters.σ, parameters.β

    if m isa SSVS_Independent
        return Distributions.InverseGamma(1 / 2, ancillary.suffstats.n / 2)
    end

    # n = length(y)


    (; n, chol_Sxx_full) = ancillary.suffstats
    z = ancillary.cache.z

    copyto!(z, β)

    maybe_ldiv!(m, parameters, z)
    LinearAlgebra.lmul!(chol_Sxx_full', z)
    # LinearAlgebra.mul!(z, chol_Sxx_full', β)


    p_γ = get_p_γ(m, parameters)
    alpha = (1 + p_γ) / 2 # 1/2 from prior on g, p_γ/2 from prior on β
    # temp = X * β
    # @assert n * sum(abs2, z) ≈ sum(abs2, temp)

    # theta = (n + sum(abs2, temp) / abs2(σ)) / 2
    theta = (n + n * sum(abs2, z) / abs2(σ)) / 2

    return Distributions.InverseGamma(alpha, theta)

end

function get_fc_β(parameters, ancillary::AncillaryData, m::AbstractBVS)

    # Sxy = vec(cov(X, y, corrected = false))
    # Sxx = cov(X, X, corrected = false)
    # prior_kernel = -1 / 2 * dot(β, inv(inv(X' * X) * g * σ²), β)
    # prior_kernel ≈ -N / 2 * dot(β, Sxx / (g * σ²), β)
    # lik_kernel   = -N / 2 * (-2 * Sxy' * β + β' * Sxx * β)
    # post_kernel  = -N / 2 * (-2 * Sxy' * β + dot(β, Sxx * (I + I / (g * σ²)), β))
    # post_kernel  ≈ prior_kernel + lik_kernel

    if m isa AbstractContinuousSS
        γ  = ones(Int, length(parameters.γ))
        γ1 = collect(1:length(parameters.γ))
    else
        γ  = parameters.γ
        γ1 = findall(isone, γ)
    end

    # @show γ1
    # Infiltrator.@infiltrate

    # TODO: not type stable?
    isempty(γ1) && return SpikeAndSlabPrior(γ, Distributions.MvNormal(Float64[], Float64[;;]))

    σ, g = parameters.σ, parameters.g
    Sxy = @view ancillary.suffstats.Sxy[γ1]

    σ² = abs2(σ)
    # X = ancillary.data.X
    n = ancillary.suffstats.n
    Sxx = view(ancillary.suffstats.Sxx, γ1, γ1)

    if m isa SSVS

        D = get_D(m, parameters)
        D⁻¹ = inv(D)

        post_precmat = n / σ² * (Sxx + (1 / g) * D⁻¹ * Sxx * D⁻¹)

    elseif m isa SSVS_Independent

        D = get_D(m, parameters)
        D⁻² = inv(D)^2

        post_precmat = n / σ² * (Sxx + D⁻²)


    else # Discrete SS

        # Sxx = StatsBase.cov(X[:, γ1], corrected = false)
        # post_precmat = n / σ² * (g / (g + 1)) * Sxx
        post_precmat = n / σ² * (1 + 1 / g) * Sxx
        # post_precmat = (1 / σ² * Sxx) * (N * I + I / g)

    end
    post_covmat  = inv(LinearAlgebra.Symmetric(post_precmat))

    post_potentialvec0 = n / σ² * Sxy
    # post_potentialvec0 = inv((1 + 1 / g  ) * Sxx) * Sxy
    post_meanvec0      = post_covmat * post_potentialvec0


    return SpikeAndSlabPrior(γ, Distributions.MvNormal(post_meanvec0, LinearAlgebra.Symmetric(post_covmat)))

    # TODO: once the above is correct, try the more efficient stuff below
#=
    _, chol_invXtX = get_chol_of_invXTX_and_invXTX(Int.(γ), ancillary.data.X, ancillary.cache.chol_XtX_over_n)

    # chol_invXtX * chol_invXtX' ≈ inv(Sxx[γ .== 1, γ .== 1]) / N
    # cholesky(inv(Sxx[γ .== 1, γ .== 1])).L / sqrt(N) ≈ chol_invXtX

    post_covmat_cholesky = Cholesky(chol_invXtX * (1 + 1 / (sqrt(g) * σ))I / sqrt(ancillary.suffstats.n))


    # Matrix(post_covmat_cholesky) ≈ Sxx * (I + I / (g * σ²)) * N
    # inv(post_covmat_cholesky)
    post_potentialvec    = -Sxy / σ²
    post_meanvec         = post_covmat_cholesky \ post_potentialvec

    n = length(ancillary.data.y)
    intercept = parameters.μ

    σ² = abs2(parameters.σ)
    g = parameters.g

    X_incl = @view ancillary.data.X[:, γ .== 1]

    # TODO: should this be multiplied with sqrt(n)?
    chol_XtX_over_n = get_chol_XtX_over_n(γ, ancillary.data, ancillary.cache)

    # β' * (N / σ² * X' * X) * β + β' * (1 / (g * σ²) * X' * X) * β ≈ β' * (1 / σ² * X' * X) * (N * I + I / g) * β

    chol_post_precmat = sqrt((n * g + 1) / (g * σ²)) * chol_XtX_over_n[2]
    post_potentialvec = -(X_incl' * (intercept .- ancillary.data.y)) / σ²
    post_potentialvec' / Cholesky(chol_post_precmat)

    return SpikeAndSlabPrior(γ, MvNormal(post_meanvec, PDMats.PDMat(post_covmat_cholesky)))
=#
end

for name in (:μ, :σ², :g, :β)

    f1 = Symbol("rand_fc_", string(name))
    f2 = Symbol("get_fc_",  string(name))
    f3 = Symbol("rand_fc_", string(name), "!")

    @eval $f1(rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = rand(rng,                         $f2(     parameters, ancillary, m))
    @eval $f1(                         parameters, ancillary::AncillaryData, m::AbstractBVS) = $f1(ancillary.rng,                  parameters, ancillary, m)
    if name !== :β
        @eval $f3(rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = parameters.$name = $f1(           rng, parameters, ancillary, m)
        @eval $f3(                         parameters, ancillary::AncillaryData, m::AbstractBVS) = $f3(ancillary.rng,              parameters, ancillary, m)
    end
    # @eval $f3(rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = Accessors.@reset parameters.$name = $f1(rng, parameters, ancillary, m)
    # @eval $f3(                         parameters, ancillary::AncillaryData, m::AbstractBVS) = $f3(Random.default_rng(),                  parameters, ancillary, m)

end

# TODO: rand_fc_β! should call rand! instead of reset?
rand_fc_β!(rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = Distributions.rand!(rng,         get_fc_β(parameters, ancillary, m), parameters.β)
rand_fc_β!(                         parameters, ancillary::AncillaryData, m::AbstractBVS) = rand_fc_β!(ancillary.rng,          parameters, ancillary, m)


rand_fc_σ( rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = sqrt(rand_fc_σ²(                          rng, parameters, ancillary, m))
rand_fc_σ(                          parameters, ancillary::AncillaryData, m::AbstractBVS) = rand_fc_σ(ancillary.rng,                parameters, ancillary, m)
rand_fc_σ!(rng::Random.AbstractRNG, parameters, ancillary::AncillaryData, m::AbstractBVS) = parameters.σ = rand_fc_σ(rng, parameters, ancillary, m)
rand_fc_σ!(                         parameters, ancillary::AncillaryData, m::AbstractBVS) = rand_fc_σ!(ancillary.rng,               parameters, ancillary, m)

# parameters
# println((parameters.μ, parameters.σ))
# rand_fc_μ!(parameters, ancillary, m);
# println((parameters.μ, parameters.σ))
# rand_fc_σ!(parameters, ancillary, m);
# println((parameters.μ, parameters.σ))

#endregion

#region sampler
function mysampler(
    data,
    m::AbstractBVS;
    # proposal_beta::AbstractBetaProposal   = BetaStdNormalProposal(),
    # proposal_gamma::AbstractGammaProposal = GammaDeterministicProposal();
    niter::Integer                        = 1000,
    nburn::Integer                        = div(niter, 10),
    draw_times                            = nothing,
    started_ns                            = time_ns(),
    rng::Random.AbstractRNG               = Random.default_rng(),
    nchains::Integer                      = 1,
    # hyperparameters                       = (rscale_sq = 1, full_conditional = false),
    initial_values::JZSInitialParameters  = JZSInitialParameters(),
    skip_within_move::Bool                = false,
    within_move_from_fc::Bool             = false,
    prior_only::Bool                      = false,
    within_move_from_fc_during_warmup::Bool = true,
    verbose::Bool                       = true
)

    # if proposal_beta isa BetaAdaptiveRWNormalProposal
    #     @assert proposal_beta.warmup1 + proposal_beta.warmup2 <= nburn
    # end

    # TODO, use multiple constructors so this is done already
    lmd = LinearModelData(data.X, data.y)

    p = size(data.X, 2)

    intercept_samples = Array{Float64}(undef, niter, 1, nchains)
    beta_samples      = Array{Float64}(undef, niter, p, nchains)
    sigma_samples     = Array{Float64}(undef, niter, 1, nchains)
    g_samples         = Array{Float64}(undef, niter, 1, nchains)
    gamma_samples     = Array{Int64}(  undef, niter, p, nchains)

    intercept_prior = Distributions.Normal(0, 1e6)
    beta_prior      = Distributions.MvNormal(zeros(p), LinearAlgebra.I(p))
    sigma_prior     = Distributions.InverseGamma(0.01, 0.01)
    g_prior         = Distributions.InverseGamma(0.5, 1.0 / 2) # TODO add N?
    gamma_prior     = Distributions.product_distribution([Distributions.Bernoulli(.5) for _ in 1:p])#Turing.filldist(Distributions.Bernoulli(0.5), p)

    model_counts_by_chain = [Dict{BitVector, Int}() for _ in 1:nchains]


    # Vector{Dict{Vector{Int}, Int}}(undef, nchains)
    prog = ProgressMeter.Progress(nchains * (niter + nburn); enabled = verbose)
    for chain in 1:nchains

        # Infiltrator.@infiltrate
        parameters = JZS_initial_to_JZS_parameters(m, initial_values, intercept_prior, sigma_prior, g_prior, beta_prior, gamma_prior; rng)
        proposal   = JZSParameters(parameters.μ, parameters.σ, parameters.g, copy(parameters.β), copy(parameters.γ))

        ancillary = AncillaryData(lmd, parameters; rng)

        if m isa SSVS
            for i in eachindex(parameters.γ)
                m.v[i] = isone(parameters.γ[i]) ? m.σ_slab[i] : m.σ_spike[i]
            end
        end

        it2 = 1

        currently_warmup = true
        for it in 1:(niter + nburn)

            if prior_only

                parameters.μ = rand(rng, intercept_prior)
                parameters.g = rand(rng, g_prior)
                parameters.σ = rand(rng, sigma_prior)

            else

                rand_fc_μ!(parameters, ancillary, m)
                rand_fc_g!(parameters, ancillary, m)
                rand_fc_σ!(parameters, ancillary, m)

            end

            rand_ssvs!(m, proposal, parameters, ancillary, it, skip_within_move, within_move_from_fc, prior_only, within_move_from_fc_during_warmup, currently_warmup)

            if it > nburn
                intercept_samples[it2, 1, chain] = parameters.μ
                beta_samples[     it2, :, chain] = parameters.β
                sigma_samples[    it2, 1, chain] = parameters.σ
                g_samples[        it2, 1, chain] = parameters.g
                gamma_samples[    it2, :, chain] = parameters.γ
                if draw_times !== nothing
                    draw_times[it2, chain] = (time_ns() - started_ns) / 1e9
                end
                it2 += 1
                currently_warmup = false

                key = BitVector(parameters.γ)
                if haskey(model_counts_by_chain[chain], key)
                    model_counts_by_chain[chain][key] += 1
                else
                    model_counts_by_chain[chain][key] = 1
                end
            end

            ProgressMeter.next!(prog)
        end
    end

    combined_samples = (
        intercept   = intercept_samples,
        sigma       = sigma_samples,
        g           = g_samples,
        beta        = beta_samples,
        gamma       = gamma_samples
    )

    estimates       = (
        intercept   = mean(vec(intercept_samples)),
        sigma       = mean(vec(sigma_samples)),
        g           = mean(vec(g_samples)),
        beta        = vec(mean(beta_samples, dims = (1, 3)))
    )

    # model_info = compute_model_info(gamma_samples)
    model_counts = isone(nchains) ? first(model_counts_by_chain) : reduce((a, b) -> mergewith(+, a, b), model_counts_by_chain)
    total_counts = sum(values(model_counts))
    model_probs  = Dict(
        key => value / total_counts
        for (key, value) in model_counts
    )

    return (
        estimates       = estimates,
        incl_probs      = vec(mean(gamma_samples, dims = (1, 3))),
        post_modelprobs = model_probs,
        samples         = combined_samples,
        model_info      = model_counts
    )
end
#endregion

#region loglikelihood

loglikelihood_regression_suffstats(suffstats_obj::LinearModelSuffStats, parameters::JZSParameters) = loglikelihood_regression_suffstats(suffstats_obj, parameters.μ, parameters.β, abs2(parameters.σ))
function loglikelihood_regression_suffstats(suffstats_obj::LinearModelSuffStats, μ::Real, β::AbstractVector{<:Real}, σ²::Real)

    (; ȳ, Syy, Sxy, Sxx, n) = suffstats_obj
    T = promote_type(typeof(μ), eltype(β), typeof(σ²))
    -n / 2 * (
        IrrationalConstants.log2π
        #=log(2pi)=# + log(σ²) + 1 / σ² * (
            (Syy + abs2(ȳ)) + abs2(μ) + dot(β, Sxx, β) - 2 * (ȳ * μ + dot(Sxy, β))
        )
    )
end


#endregion

#region rao-blackwellization
function logjoint_suffstats(parameters::JZSParameters, ancillary::AncillaryData, m::MOMS2)
    loglikelihood_regression_suffstats(ancillary.suffstats, parameters) +
        dprior_beta_suffstats(parameters, ancillary, m) +
        dprior_μσ²(parameters) +
        dprior_g(parameters, ancillary) +
        sum(γᵢ -> logpdf(Bernoulli(0.5), γᵢ), parameters.γ) # prior on γ
        # logpdf(filldist(Bernoulli(0.5), length(parameters.γ)), parameters.γ)

end

function marginal_logjoint_suffstats(parameters::JZSParameters, ancillary::AncillaryData, m::MOMS2)
end

#endregion

# Legacy/deprecated block removed during Phase 2 cleanup.
