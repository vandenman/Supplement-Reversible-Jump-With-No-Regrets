if !isdefined(Main, :_GPCM_MCMC_FUNCTIONS_LOADED)
    const _GPCM_MCMC_FUNCTIONS_LOADED = Ref(false)
end

if !_GPCM_MCMC_FUNCTIONS_LOADED[]
    using Random, LinearAlgebra, Dates
    using StatsBase

    using Turing, DynamicPPL
    import AdvancedHMC, LogDensityProblems, LogDensityProblemsAD, AbstractMCMC
    import Bijectors
    import OnlineStatsBase

    import Mooncake, ADTypes, ForwardDiff
    import ChainRulesCore, ChainRulesTestUtils

    import Makie, CairoMakie, Colors, ColorSchemes, KernelDensity, Printf
    using CairoMakie: @L_str
    import LogExpFunctions
    import GraphMakie, Graphs, SimpleWeightedGraphs as SWG

    import CSV, JLD2, CodecZlib
    import DataFrames as DF

    using BenchmarkTools
    import ProgressLogging, ProgressMeter
    import Optim
    import MCMCDiagnosticTools
    import PrettyTables

    import FillArrays, PDMats
    import LoopVectorization, VectorizedReduction

    abstract type AbstractModelProposal{F} <: Distributions.DiscreteDistribution{F} end
    abstract type AbstractParameterProposal{F} <: Distributions.ContinuousDistribution{F} end

    get_proposal_dist_γᵢ_θᵢ(dproposal_γ, dproposal_θ, i::Integer) = get_proposal_dist_γᵢ(dproposal_γ, i), get_proposal_dist_θᵢ(dproposal_θ, i)
    get_proposal_dist_γᵢ(dproposal_γ::AbstractModelProposal, ::Integer) = dproposal_γ
    get_proposal_dist_γᵢ(dproposal_γ::AbstractVector{<:AbstractModelProposal}, i::Integer) = dproposal_γ[i]

    get_proposal_dist_θᵢ(dproposal_θ::AbstractParameterProposal, ::Integer) = dproposal_θ
    get_proposal_dist_θᵢ(dproposal_θ::AbstractVector{<:AbstractParameterProposal}, i::Integer) = dproposal_θ[i]

    function _update_params!!(::AbstractParameterProposal, current_γ::AbstractVector, current_θ::AbstractVector, proposal_γ::AbstractVector, proposal_θ::AbstractVector, ::Integer, ::Bool)
        copyto!(current_γ, proposal_γ)
        copyto!(current_θ, proposal_θ)
    end
    function _update_params!!(::AbstractParameterProposal, current_θ::AbstractVector, proposal_θ::AbstractVector, i::Integer, ::Bool)
        current_θ[i] = proposal_θ[i]
    end

    function initialize_proposal_pre_within!(::AbstractParameterProposal) end
    function finalize_proposal_post_within!(::AbstractParameterProposal) end
    function initialize_proposal_pre_between!(::AbstractParameterProposal) end
    function finalize_proposal_post_between!(::AbstractParameterProposal) end

    function initialize_proposal_pre_within!(::AbstractVector{<:AbstractParameterProposal}) end
    function finalize_proposal_post_within!(::AbstractVector{<:AbstractParameterProposal}) end
    function initialize_proposal_pre_between!(::AbstractVector{<:AbstractParameterProposal}) end
    function finalize_proposal_post_between!(::AbstractVector{<:AbstractParameterProposal}) end

    const SingletonOrVec{T} = Union{T,AbstractVector{T}}
    struct MOMS{space,
        TELTYPE<:AbstractModelProposal,
        UELTYPE<:AbstractParameterProposal,
        T<:SingletonOrVec{TELTYPE},
        U<:SingletonOrVec{UELTYPE},
        F<:Any
    } <: AbstractMCMC.AbstractSampler
        proposal_γ::T
        proposal_θ::U
        warmup1::Int
        warmup2::Int
        iter::Base.RefValue{Int}
        acceptance_counts::Vector{Int}
        f::F
        proposal_history::Matrix{Tuple{Float64,Bool}}
    end

    getspace(::MOMS{space}) where {space} = space

    struct Deterministic_γ_proposal <: AbstractModelProposal{Distributions.Univariate} end
    struct StaticRandomWalk_θ_proposal <: AbstractParameterProposal{Distributions.Univariate} end

    include(joinpath(@__DIR__, "..", "utils", "spike_and_slab_prior.jl"))
    include(joinpath(@__DIR__, "log_message.jl"))
    include(joinpath(@__DIR__, "data_readers.jl"))
    include(joinpath(@__DIR__, "helper_functions.jl"))
    include(joinpath(@__DIR__, "gpcm_functions.jl"))
    include(joinpath(@__DIR__, "gpcm_custom_mcmc.jl"))

    _GPCM_MCMC_FUNCTIONS_LOADED[] = true
end