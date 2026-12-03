#=
    Custom MCMC Sampler for Generalized Partial Credit Model (GPCM)

    This implements an adaptive Metropolis-Hastings sampler with optional
    variable selection for factor loadings (α_offdiag) using a deterministic scan.

=#

#region imports
using Random, LinearAlgebra
using Distributions
using ProgressMeter
using MCMCChains
using FillArrays
#endregion

#region State and Configuration structs

"""
    GPCMState

Holds the current state of MCMC parameters for the GPCM.

# Fields
- `β::Matrix{Float64}` - Item difficulty parameters (K × (M-1))
- `θ::Matrix{Float64}` - Person latent traits (N × Q)
- `α_diag::Vector{Float64}` - Diagonal factor loadings (Q), must be positive
- `α_offdiag::Vector{Float64}` - Off-diagonal factor loadings (E_offdiag)
- `γ::Vector{Int}` - Variable selection indicators for α_offdiag (0 or 1)
- `b::Matrix{Float64}` - Cumulative difficulties (K × M), derived from β
- `α::Matrix{Float64}` - Full factor loading matrix (K × Q)
- `exp_b::Matrix{Float64}` - Cached exp.(.-b) for efficient likelihood computation
"""
mutable struct GPCMState
    β::Matrix{Float64}
    θ::Matrix{Float64}
    α_diag::Vector{Float64}
    α_offdiag::Vector{Float64}
    γ::Vector{Int}
    b::Matrix{Float64}
    α::Matrix{Float64}
    exp_b::Matrix{Float64}
end

"""
    update_exp_b!(state::GPCMState)

Update the entire exp_b cache from state.b. Call after bulk changes to b.
"""
function update_exp_b!(state::GPCMState)
    @. state.exp_b = exp(-state.b)
    return state.exp_b
end

"""
    update_exp_b_row!(state::GPCMState, k::Int)

Update only row k of exp_b. More efficient when only one item's β changes.
"""
function update_exp_b_row!(state::GPCMState, k::Int)
    for m in axes(state.b, 2)
        state.exp_b[k, m] = exp(-state.b[k, m])
    end
    return nothing
end

function gpcm_map_parameters(result, target)
    if !hasproperty(result, :params)  # Older Turing ModeResult uses a flat NamedArray.
        return result.values.array
    end
    p = result.params
    β, θ, offdiag, diag = p[@varname(β)], p[@varname(θ)], p[@varname(α_offdiag)], p[@varname(α_diag)]
    @assert size(β) == (target.K, target.M - 1) && size(θ) == (target.N, target.Q)
    @assert length(offdiag) == target.E_offdiag && length(diag) == target.Q && all(>(0), diag)
    return vcat(vec(β), vec(θ), offdiag, diag)
end

"""
    GPCMState(ℓπ::LogTargetDensityMGPCMManGrad, map_estimate)

Construct a GPCMState from a MAP estimate and log-density struct.

The parameters are extracted from the flattened parameter vector in the supplied vector or named MAP parameter blocks
following the order: β, θ, α_offdiag, α_diag.

# Arguments
- `ℓπ::LogTargetDensityMGPCMManGrad`: Log-density struct containing dimensions (N, K, M, Q)
- `map_estimate`: MAP result or flattened parameter vector

# Returns
- `GPCMState`: Initialized state with computed `b` (from β) and `α` (from diagonal/off-diagonal elements)
"""
function GPCMState(ℓπ::LogTargetDensityMGPCMManGrad, map_estimate)
    θ_init = if map_estimate isa Turing.Optimisation.ModeResult
        gpcm_map_parameters(map_estimate, ℓπ)
    else
        map_estimate
    end

    N, K = size(ℓπ.X)
    M = ℓπ.M
    Q = ℓπ.Q

    E_all = K * Q - (Q * (Q - 1) ÷ 2)
    E_diag = Q
    E_offdiag = E_all - E_diag

    n_β = K * (M - 1)
    n_θ = N * Q
    n_α_offdiag = E_offdiag
    n_α_diag = Q

    idx = 1
    β_init = reshape(θ_init[idx:idx+n_β-1], K, M - 1)
    idx += n_β
    θ_init_mat = reshape(θ_init[idx:idx+n_θ-1], N, Q)
    idx += n_θ
    α_offdiag_init = θ_init[idx:idx+n_α_offdiag-1]
    idx += n_α_offdiag
    α_diag_init = θ_init[idx:idx+n_α_diag-1]

    b_init = zeros(K, M)
    α_matrix_init = zeros(K, Q)
    γ_init = ones(Int, E_offdiag)
    exp_b_init = zeros(K, M)

    state = GPCMState(β_init, θ_init_mat, α_diag_init, α_offdiag_init, γ_init, b_init, α_matrix_init, exp_b_init)
    β2b!(state.b, state.β)
    Λ_from_diag_and_offdiag!(state.α, state.α_diag, state.α_offdiag, state.γ)
    update_exp_b!(state)

    return state
end

"""
    AdaptiveMHState

Holds the adaptive state for Metropolis-Hastings proposals.
"""
mutable struct AdaptiveMHState
    σ_β::Matrix{Float64}        # Proposal SDs for β
    σ_θ::Matrix{Float64}        # Proposal SDs for θ
    σ_α_diag::Vector{Float64}   # Proposal SDs for log(α_diag)
    σ_α_offdiag::Vector{Float64} # Proposal SDs for α_offdiag

    # Acceptance counters (for monitoring during warmup)
    n_accept_β::Matrix{Int}
    n_accept_θ::Matrix{Int}
    n_accept_α_diag::Vector{Int}
    n_accept_α_offdiag::Vector{Int}
    n_accept_γ::Vector{Int}
end

"""
    GPCMMCMCConfig

Configuration for the GPCM MCMC sampler.
"""
Base.@kwdef struct GPCMMCMCConfig
    n_samples::Int = 10_000
    n_warmup::Int = 5_000
    variable_selection::Bool = false
    target_accept::Float64 = 0.44  # Optimal for univariate
    σ_init::Float64 = 1.0
    thin::Int = 1
    verbose::Bool = true
end

#endregion

#region Helper functions

"""
Convert β to cumulative b matrix.
"""
function β2b!(b::Matrix, β::Matrix)
    b[:, 1] .= zero(eltype(β))
    for m in 2:size(b, 2), k in axes(β, 1)
        b[k, m] = b[k, m-1] + β[k, m-1]
    end
    return b
end

"""
Construct full α matrix from diagonal and off-diagonal elements.
The matrix is lower triangular with positive diagonal.
"""
function Λ_from_diag_and_offdiag!(α::Matrix, α_diag::Vector, α_offdiag::Vector, γ::Vector)
    K, Q = size(α)
    fill!(α, zero(eltype(α)))

    # Set diagonal
    for q in 1:Q
        α[q, q] = α_diag[q]
    end

    # Set off-diagonal (lower triangular, taking γ into account)
    c = 1
    for q in 1:Q
        for k in (q+1):K
            α[k, q] = γ[c] * α_offdiag[c]
            c += 1
        end
    end
    return α
end

"""
Robbins-Monro adaptation for proposal standard deviation.
"""
function adapt_σ(σ::Float64, log_α::Float64, iter::Int, target::Float64)
    γ_rate = inv(iter^0.75)
    prob = log_α > 0 ? one(log_α) : exp(log_α)
    log_σ = log(σ) + γ_rate * (prob - target)
    return exp(log_σ)
end

"""
    Compute the GPCM log-likelihood.
    Uses loglik_new4_with_rrule from gpcm_functions.jl
"""
function gpcm_loglik(state::GPCMState, ℓπ::T) where {T<:LogTargetDensityMGPCMManGrad}
    # Reuse the buffers in ℓπ
    # Note: ℓπ.X is already set
    # We pass state parameters
    return loglik_new4_with_rrule(state.α, state.θ, state.b, ℓπ)
end

"""
Compute log prior for all parameters.
"""
function gpcm_logprior(state::GPCMState, πα_diag_a::Float64, πα_diag_b::Float64)
    logp = zero(Float64)

    # β ~ Normal(0, 1)
    for β_i in state.β
        logp += logpdf(Normal(0, 1), β_i)
    end

    # θ ~ Normal(0, 1)
    for θ_i in state.θ
        logp += logpdf(Normal(0, 1), θ_i)
    end

    # α_diag ~ InverseGamma(a, b)
    for α_d in state.α_diag
        logp += logpdf(InverseGamma(πα_diag_a, πα_diag_b), α_d)
    end

    # α_offdiag | γ ~ Normal(0, 1) if γ=1, point mass at 0 if γ=0
    for (i, γ_i) in enumerate(state.γ)
        if γ_i == 1
            logp += logpdf(Normal(0, 1), state.α_offdiag[i])
        end
        # γ ~ Bernoulli(0.5), log(0.5) = -log(2)
        logp += -log(2)
    end

    return logp
end

"""
    Compute log joint (log posterior up to normalizing constant).
"""
function gpcm_logjoint(state::GPCMState, ℓπ::T, πα_diag_a::Float64, πα_diag_b::Float64) where {T<:LogTargetDensityMGPCMManGrad}
    return gpcm_loglik(state, ℓπ) +
           gpcm_logprior(state, πα_diag_a, πα_diag_b)
end

#endregion

#region Sampling functions

"""
    Sample β using adaptive MH with deterministic scan.
    Uses optimized logjoint_ratio_β for efficiency.
"""
function sample_β!(state::GPCMState, ℓπ::T, mh_state::AdaptiveMHState,
    πα_diag_a::Float64, πα_diag_b::Float64, iter::Int,
    config::GPCMMCMCConfig, rng = Random.default_rng()) where {T<:LogTargetDensityMGPCMManGrad}
    K, Mm1 = size(state.β)
    M = size(state.b, 2)

    # Temporary storage for old b row and exp_b row
    b_row_old = Vector{Float64}(undef, M)
    exp_b_row_old = Vector{Float64}(undef, M)

    for k in 1:K, m in 1:Mm1
        # Propose new value
        β_old = state.β[k, m]
        β_new = β_old + randn(rng) * mh_state.σ_β[k, m]

        # Save old b row and exp_b row (only row k changes when β[k,m] changes)
        copyto!(b_row_old, view(state.b, k, :))
        copyto!(exp_b_row_old, view(state.exp_b, k, :))

        # Update β and recompute b for row k
        state.β[k, m] = β_new
        β2b!(state.b, state.β)
        update_exp_b_row!(state, k)

        # Compute acceptance ratio using efficient function
        log_α = logjoint_ratio_β(ℓπ, state, k, m, β_old, β_new, b_row_old, exp_b_row_old)

        # Accept or reject
        if log(rand(rng)) < log_α
            mh_state.n_accept_β[k, m] += 1
            # state already updated with new values
        else
            # Reject: restore old values
            state.β[k, m] = β_old
            copyto!(view(state.b, k, :), b_row_old)
            copyto!(view(state.exp_b, k, :), exp_b_row_old)
        end

        # Adapt proposal SD during warmup
        if iter <= config.n_warmup
            mh_state.σ_β[k, m] = adapt_σ(mh_state.σ_β[k, m], log_α, iter, config.target_accept)
        end
    end
end

"""
    Sample θ using adaptive MH with deterministic scan.
    Uses optimized logjoint_ratio_θ for efficiency.
"""
function sample_θ!(state::GPCMState, ℓπ::T, mh_state::AdaptiveMHState,
    πα_diag_a::Float64, πα_diag_b::Float64, iter::Int,
    config::GPCMMCMCConfig, rng = Random.default_rng()) where {T<:LogTargetDensityMGPCMManGrad}
    N, Q = size(state.θ)

    for n in 1:N, q in 1:Q
        # Propose new value
        θ_old = state.θ[n, q]
        θ_new = θ_old + randn(rng) * mh_state.σ_θ[n, q]

        # Compute acceptance ratio using efficient function
        log_α = logjoint_ratio_θ(ℓπ, state, n, q, θ_old, θ_new)

        # Accept or reject
        if log(rand(rng)) < log_α
            state.θ[n, q] = θ_new
            mh_state.n_accept_θ[n, q] += 1
        end
        # else: state.θ[n, q] stays as θ_old (no update needed)

        # Adapt proposal SD during warmup
        if iter <= config.n_warmup
            mh_state.σ_θ[n, q] = adapt_σ(mh_state.σ_θ[n, q], log_α, iter, config.target_accept)
        end
    end
end

"""
    Sample α_diag using adaptive MH on log scale (since α_diag > 0).
    Uses optimized logjoint_ratio_α_diag for efficiency.
"""
function sample_α_diag!(state::GPCMState, ℓπ::T, mh_state::AdaptiveMHState,
    πα_diag_a::Float64, πα_diag_b::Float64, iter::Int,
    config::GPCMMCMCConfig, rng = Random.default_rng()) where {T<:LogTargetDensityMGPCMManGrad}
    Q = length(state.α_diag)

    for q in 1:Q
        # Propose on log scale
        log_α_old = log(state.α_diag[q])
        log_α_new = log_α_old + randn(rng) * mh_state.σ_α_diag[q]
        α_new = exp(log_α_new)
        α_old = state.α_diag[q]

        # Save old α matrix and update
        α_matrix_old = copy(state.α)
        state.α_diag[q] = α_new
        Λ_from_diag_and_offdiag!(state.α, state.α_diag, state.α_offdiag, state.γ)
        α_matrix_new = state.α

        # Compute acceptance ratio (including Jacobian for log transform)
        log_ratio = logjoint_ratio_α_diag(ℓπ, state, q, α_old, α_new,
            α_matrix_old, α_matrix_new, πα_diag_a, πα_diag_b)
        log_jacobian = log_α_new - log_α_old  # Jacobian for exp transform
        log_α_mh = log_ratio + log_jacobian

        # Accept or reject
        if log(rand(rng)) < log_α_mh
            mh_state.n_accept_α_diag[q] += 1
            # state already updated
        else
            state.α_diag[q] = α_old
            copyto!(state.α, α_matrix_old)
        end

        # Adapt proposal SD during warmup
        if iter <= config.n_warmup
            mh_state.σ_α_diag[q] = adapt_σ(mh_state.σ_α_diag[q], log_α_mh, iter, config.target_accept)
        end
    end
end

"""
    Sample α_offdiag using adaptive MH (only for γ[i] = 1 entries).
    Uses optimized logjoint_ratio_α_offdiag for efficiency.
"""
function sample_α_offdiag!(state::GPCMState, ℓπ::T, mh_state::AdaptiveMHState,
    πα_diag_a::Float64, πα_diag_b::Float64, iter::Int,
    config::GPCMMCMCConfig, rng = Random.default_rng()) where {T<:LogTargetDensityMGPCMManGrad}
    E_offdiag = length(state.α_offdiag)

    for i in 1:E_offdiag
        # Skip if γ[i] = 0 (α_offdiag[i] is constrained to 0)
        if state.γ[i] == 0
            continue
        end

        # Propose new value
        α_old = state.α_offdiag[i]
        α_new = α_old + randn(rng) * mh_state.σ_α_offdiag[i]
        γ_val = state.γ[i]

        # Save old α matrix and update
        α_matrix_old = copy(state.α)
        state.α_offdiag[i] = α_new
        Λ_from_diag_and_offdiag!(state.α, state.α_diag, state.α_offdiag, state.γ)
        α_matrix_new = state.α

        # Compute acceptance ratio using efficient function
        log_α_mh = logjoint_ratio_α_offdiag(ℓπ, state, i, α_old, α_new, γ_val, γ_val,
            α_matrix_old, α_matrix_new)

        # Accept or reject
        if log(rand(rng)) < log_α_mh
            mh_state.n_accept_α_offdiag[i] += 1
            # state already updated
        else
            state.α_offdiag[i] = α_old
            copyto!(state.α, α_matrix_old)
        end

        # Adapt proposal SD during warmup
        if iter <= config.n_warmup
            mh_state.σ_α_offdiag[i] = adapt_σ(mh_state.σ_α_offdiag[i], log_α_mh, iter, config.target_accept)
        end
    end
end

"""
    Sample γ (variable selection) using deterministic scan Gibbs-like moves.
    When toggling γ[i]: 0→1 requires proposing α_offdiag[i] from prior,
                        1→0 sets α_offdiag[i] to 0
    Uses optimized logjoint_ratio_α_offdiag for efficiency.
"""
function sample_γ!(state::GPCMState, ℓπ::T, mh_state::AdaptiveMHState,
    πα_diag_a::Float64, πα_diag_b::Float64, iter::Int,
    config::GPCMMCMCConfig, rng = Random.default_rng()) where {T<:LogTargetDensityMGPCMManGrad}
    E_offdiag = length(state.γ)

    for i in 1:E_offdiag
        γ_old = state.γ[i]
        α_old = state.α_offdiag[i]

        if γ_old == 0
            # Propose γ[i] = 1 and α_offdiag[i] from prior Normal(0, 1)
            γ_new = 1
            α_new = randn(rng)

            # Proposal ratio: q(0→1) / q(1→0) = pdf(Normal(0,1), α_new) / 1
            log_proposal_ratio = -logpdf(Normal(0, 1), α_new)
        else
            # Propose γ[i] = 0 and α_offdiag[i] = 0
            γ_new = 0
            α_new = 0.0

            # Proposal ratio: q(1→0) / q(0→1) = 1 / pdf(Normal(0,1), α_old)
            log_proposal_ratio = logpdf(Normal(0, 1), α_old)
        end

        # Save old α matrix and update temporarily
        α_matrix_old = copy(state.α)
        state.γ[i] = γ_new
        state.α_offdiag[i] = α_new
        Λ_from_diag_and_offdiag!(state.α, state.α_diag, state.α_offdiag, state.γ)
        α_matrix_new = state.α

        # Compute acceptance ratio using efficient function
        log_ratio = logjoint_ratio_α_offdiag(ℓπ, state, i, α_old, α_new, γ_old, γ_new,
            α_matrix_old, α_matrix_new)
        log_α_mh = log_ratio + log_proposal_ratio

        # Accept or reject
        if log(rand(rng)) < log_α_mh
            mh_state.n_accept_γ[i] += 1
            # state already updated
        else
            state.γ[i] = γ_old
            state.α_offdiag[i] = α_old
            copyto!(state.α, α_matrix_old)
        end
    end
end

#endregion

#region Main MCMC function

"""
    gpcm_mcmc(X, M, Q; kwargs...)

Run custom MCMC sampler for the Generalized Partial Credit Model.

# Arguments
- `X::Matrix{Int}`: Data matrix (N × K), values in 0:(M-1)
- `M::Int`: Number of response categories
- `Q::Int`: Number of latent factors

# Keyword Arguments
- `n_samples::Int = 10_000`: Number of posterior samples
- `n_warmup::Int = 5_000`: Number of warmup iterations for adaptation
- `variable_selection::Bool = false`: Enable variable selection for α_offdiag
- `init::Union{Nothing, GPCMState} = nothing`: Initial state
- `config::GPCMMCMCConfig = GPCMMCMCConfig(...)`: Full configuration

# Returns
- `MCMCChains.Chains`: Posterior samples
"""
function gpcm_mcmc(X::Matrix{Int}, M::Int, Q::Int;
    rng = Random.default_rng(),
    n_samples::Int=10_000,
    n_warmup::Int=5_000,
    variable_selection::Bool=false,
    init::Union{Nothing,GPCMState}=nothing,
    thin::Int=1,
    verbose::Bool=true)

    config = GPCMMCMCConfig(
        n_samples=n_samples,
        n_warmup=n_warmup,
        variable_selection=variable_selection,
        thin=thin,
        verbose=verbose
    )

    return gpcm_mcmc(X, M, Q, config; init=init, rng)
end

function gpcm_mcmc(X::Matrix{Int}, M::Int, Q::Int, config::GPCMMCMCConfig;
    init::Union{Nothing,GPCMState}=nothing, rng = Random.default_rng())

    N, K = size(X)

    # Compute dimensions
    E_all = K * Q - (Q * (Q - 1) ÷ 2)
    E_diag = Q
    E_offdiag = E_all - E_diag

    # Prior parameters for α_diag ~ InverseGamma(a, b)
    m = 5 / 3
    v = 1 / 3
    πα_diag_a = abs2(m) / v + 2
    πα_diag_b = m * (πα_diag_a - 1)

    # Initialize state
    state = if isnothing(init)
        β = randn(rng, K, M - 1)
        θ = randn(rng, N, Q)
        α_diag = rand(rng, InverseGamma(πα_diag_a, πα_diag_b), Q)
        γ = config.variable_selection ? rand(rng, 0:1, E_offdiag) : ones(Int, E_offdiag)
        α_offdiag = γ .* randn(rng, E_offdiag)
        b = zeros(K, M)
        α = zeros(K, Q)
        exp_b = zeros(K, M)

        state = GPCMState(β, θ, α_diag, α_offdiag, γ, b, α, exp_b)
        β2b!(state.b, state.β)
        Λ_from_diag_and_offdiag!(state.α, state.α_diag, state.α_offdiag, state.γ)
        update_exp_b!(state)
        state
    else
        # Ensure exp_b is initialized for externally provided state
        if !isdefined(init, :exp_b) || size(init.exp_b) != size(init.b)
            error("Provided init state must have exp_b field initialized. Use update_exp_b!(state) after creating the state.")
        end
        init
    end

    # Initialize adaptive MH state
    mh_state = AdaptiveMHState(
        fill(config.σ_init, K, M - 1),      # σ_β
        fill(config.σ_init, N, Q),           # σ_θ
        fill(config.σ_init, Q),              # σ_α_diag
        fill(config.σ_init, E_offdiag),      # σ_α_offdiag
        zeros(Int, K, M - 1),                # n_accept_β
        zeros(Int, N, Q),                    # n_accept_θ
        zeros(Int, Q),                       # n_accept_α_diag
        zeros(Int, E_offdiag),               # n_accept_α_offdiag
        zeros(Int, E_offdiag)                # n_accept_γ
    )

    # Initialize log-density struct with pre-allocated buffers
    # This must be available in the current scope (from gpcm_functions.jl)
    ℓπ = LogTargetDensityMGPCMManGrad(X, M, Q)

    # Compute number of samples to store
    n_stored = (config.n_samples - 1) ÷ config.thin + 1

    # Storage for samples
    samples_β = zeros(n_stored, K * (M - 1))
    samples_θ = zeros(n_stored, N * Q)
    samples_α_diag = zeros(n_stored, Q)
    samples_α_offdiag = zeros(n_stored, E_offdiag)
    samples_γ = config.variable_selection ? zeros(Int, n_stored, E_offdiag) : nothing

    # Total iterations
    n_total = config.n_warmup + config.n_samples

    # Progress meter
    prog = config.verbose ? ProgressMeter.Progress(n_total, desc="GPCM MCMC: ") : nothing

    sample_idx = 0
    start_time = Dates.now()
    for iter in 1:n_total
        # Sample each parameter block
        sample_β!(state, ℓπ, mh_state, πα_diag_a, πα_diag_b, iter, config, rng)
        sample_θ!(state, ℓπ, mh_state, πα_diag_a, πα_diag_b, iter, config, rng)
        sample_α_diag!(state, ℓπ, mh_state, πα_diag_a, πα_diag_b, iter, config, rng)
        sample_α_offdiag!(state, ℓπ, mh_state, πα_diag_a, πα_diag_b, iter, config, rng)

        if config.variable_selection
            sample_γ!(state, ℓπ, mh_state, πα_diag_a, πα_diag_b, iter, config, rng)
        end

        # Store samples (after warmup, respecting thinning)
        if iter > config.n_warmup
            post_warmup_iter = iter - config.n_warmup
            if (post_warmup_iter - 1) % config.thin == 0
                sample_idx += 1
                samples_β[sample_idx, :] = vec(state.β)
                samples_θ[sample_idx, :] = vec(state.θ)
                samples_α_diag[sample_idx, :] = state.α_diag
                samples_α_offdiag[sample_idx, :] = state.α_offdiag
                if config.variable_selection
                    samples_γ[sample_idx, :] = state.γ
                end
            end
        end

        # Update progress
        !isnothing(prog) && ProgressMeter.next!(prog)
    end
    stop_time = Dates.now()

    # Create parameter names
    names_β = ["β[$k,$m]" for m in 1:(M-1) for k in 1:K]
    names_θ = ["θ[$n,$q]" for q in 1:Q for n in 1:N]
    names_α_diag = ["α_diag[$q]" for q in 1:Q]
    names_α_offdiag = ["α_offdiag[$i]" for i in 1:E_offdiag]

    # Combine samples
    if config.variable_selection
        names_γ = ["γ[$i]" for i in 1:E_offdiag]
        all_samples = hcat(samples_β, samples_θ, samples_α_diag, samples_α_offdiag, Float64.(samples_γ))
        all_names = vcat(names_β, names_θ, names_α_diag, names_α_offdiag, names_γ)
    else
        all_samples = hcat(samples_β, samples_θ, samples_α_diag, samples_α_offdiag)
        all_names = vcat(names_β, names_θ, names_α_diag, names_α_offdiag)
    end

    # Create MCMCChains object
    chain = MCMCChains.Chains(all_samples, Symbol.(all_names), info=(; start_time=start_time, stop_time=stop_time))

    return chain
end

#endregion

#region Exports
# export GPCMState, GPCMMCMCConfig, gpcm_mcmc, gpcm_loglik
#endregion

#region Optimized log-ratio functions
# These functions compute the log-ratio of the joint distribution when only one parameter changes.
# This avoids recomputing the entire log-joint for each single-parameter update.

"""
    logjoint_ratio_θ(ℓπ, state, n, q, θ_old, θ_new)

Compute log p(θ_new | rest) - log p(θ_old | rest) efficiently.
Only person n's likelihood contribution and the prior for θ[n,q] change.
"""
function logjoint_ratio_θ(ℓπ::T, state::GPCMState, n::Int, q::Int, θ_old::Float64, θ_new::Float64) where {T<:LogTargetDensityMGPCMManGrad}
    X = ℓπ.X
    α = state.α
    θ = state.θ
    exp_b = state.exp_b
    K = size(X, 2)
    M = size(state.b, 2)

    # Prior ratio: log p(θ_new) - log p(θ_old) for Normal(0,1)
    prior_ratio = logpdf(Normal(0, 1), θ_new) - logpdf(Normal(0, 1), θ_old)

    # Likelihood ratio: only person n's contribution changes
    likelihood_ratio = zero(Float64)

    @inbounds for k in 1:K
        # Compute old and new dot products
        dotprod_old = zero(Float64)
        dotprod_new = zero(Float64)
        for q2 in 1:size(α, 2)
            αkq = α[k, q2]
            if q2 == q
                dotprod_old += αkq * θ_old
                dotprod_new += αkq * θ_new
            else
                θnq = θ[n, q2]
                dotprod_old += αkq * θnq
                dotprod_new += αkq * θnq
            end
        end

        xₙₖ = X[n, k]
        likelihood_ratio += fused_loglik_update(dotprod_old, dotprod_new, xₙₖ, exp_b, k, M)
    end

    return prior_ratio + likelihood_ratio
end

"""
Optimized version of `helper_mem .= (0:M-1) .* dotprod .- view(b, k, :)`
does repeated addition rather than multiplying dotprod by m-1
"""
function numerator_helper!(helper_mem, dotprod, b, k, M)
    dotprod_times_m_minus_1 = zero(dotprod)
    for m in 1:M
        helper_mem[m] = dotprod_times_m_minus_1 - b[k, m]
        dotprod_times_m_minus_1 += dotprod
    end
end
# function numerator_helper!(helper_mem, dotprod, b, k, M)
#     for m in 1:M
#         helper_mem[m] = (m - 1) * dotprod - b[k, m]
#     end
# end


# naive but way faster than LogExpFunctions.logsumexp
function custom_log_sum_exp(itr)
    max_itr = maximum(itr)
    result = zero(max_itr)
    for val in itr
        result += exp(val - max_itr)
    end
    return max_itr + log(result)
end


function orig_loglik_update(helper_mem, dotprod_old, dotprod_new, xₙₖ, b, k, M)
    # Old contribution
    log_num_old = xₙₖ * dotprod_old - b[k, xₙₖ+1]
    numerator_helper!(helper_mem, dotprod_old, b, k, M)
    log_den_old = custom_log_sum_exp(helper_mem)
    loglik_old = log_num_old - log_den_old

    # New contribution
    log_num_new = xₙₖ * dotprod_new - b[k, xₙₖ+1]
    numerator_helper!(helper_mem, dotprod_new, b, k, M)
    log_den_new = custom_log_sum_exp(helper_mem)
    loglik_new = log_num_new - log_den_new
    return loglik_new - loglik_old
end

function fused_loglik_update(dotprod_old, dotprod_new, xₙₖ, exp_b, k, M)

    delta_log_num = xₙₖ * (dotprod_new - dotprod_old)
    g_old = exp(dotprod_old)
    g_new = exp(dotprod_new)

    sum_old = zero(g_old)
    sum_new = zero(g_new)

    cur_g_old = one(g_old)
    cur_g_new = one(g_new)
    for m in 1:M
        term_base = exp_b[k, m]
        # sum_old += cur_g_old * term_base
        # sum_new += cur_g_new * term_base
        sum_old = muladd(cur_g_old, term_base, sum_old)
        sum_new = muladd(cur_g_new, term_base, sum_new)

        cur_g_old *= g_old
        cur_g_new *= g_new
    end

    return delta_log_num - log(sum_new / sum_old)
end

function fused_loglik_update_same_dp(dotprod, xₙₖ, exp_b_old, exp_b_new, k, M)
    idx = xₙₖ + 1
    delta_log_num = log(exp_b_new[k, idx] / exp_b_old[k, idx])

    g = exp(dotprod)
    sum_old = zero(g)
    sum_new = zero(g)
    cur_g = one(g)

    for m in 1:M
        sum_old = muladd(cur_g, exp_b_old[k, m], sum_old)
        sum_new = muladd(cur_g, exp_b_new[k, m], sum_new)
        cur_g *= g
    end

    return delta_log_num - log(sum_new / sum_old)
end

# dotprod_old = 1.0
# dotprod_new = 2.0
# xₙₖ = X[2, 5]
# k = 5
# exp_b = exp.(.-parameters.b)
# helper_mem = Vector{Float64}(undef, M)

# v1 = orig_loglik_update(helper_mem, dotprod_old, dotprod_new, xₙₖ, parameters.b, k, M)
# v2 = fused_loglik_update(dotprod_old, dotprod_new, xₙₖ, exp_b, k, M)
# v1 - v2

# b00 = @benchmark orig_loglik_update($helper_mem, $dotprod_old, $dotprod_new, $xₙₖ, $parameters.b, $k, $M)
# b01 = @benchmark fused_loglik_update($dotprod_old, $dotprod_new, $xₙₖ, $exp_b, $k, $M)
# judge(median(b01), median(b00))


"""
    logjoint_ratio_β(ℓπ, state, k, m_idx, β_old, β_new, b_row_old, exp_b_row_old)

Compute log p(β_new | rest) - log p(β_old | rest) efficiently.
Only item k's likelihood contribution and the prior for β[k,m] change.
b_row_old and exp_b_row_old are row k of b and exp_b before the change.
state.b and state.exp_b contain the new values after the proposed change.
"""
function logjoint_ratio_β(ℓπ::T, state::GPCMState, k::Int, m_idx::Int, β_old::Float64, β_new::Float64,
    b_row_old::Vector{Float64}, exp_b_row_old::Vector{Float64}) where {T<:LogTargetDensityMGPCMManGrad}
    X = ℓπ.X
    α = state.α
    θ = state.θ
    N = size(X, 1)
    M = length(b_row_old)

    # Prior ratio: log p(β_new) - log p(β_old) for Normal(0,1)
    prior_ratio = logpdf(Normal(0, 1), β_new) - logpdf(Normal(0, 1), β_old)

    # Likelihood ratio: only item k's contribution changes
    likelihood_ratio = zero(Float64)

    @inbounds for n in 1:N
        dotprod = dot(view(α, k, :), view(θ, n, :))
        xₙₖ = X[n, k]

        # Use fused update with row vectors
        likelihood_ratio += fused_loglik_update_same_dp_row(dotprod, xₙₖ, exp_b_row_old, view(state.exp_b, k, :), M)
    end

    return prior_ratio + likelihood_ratio
end

"""
    fused_loglik_update_same_dp_row(dotprod, xₙₖ, exp_b_row_old, exp_b_row_new, M)

Compute the log-likelihood ratio for a single person when b changes but dotprod stays the same.
Uses row vectors instead of full matrices for efficiency.
"""
function fused_loglik_update_same_dp_row(dotprod, xₙₖ, exp_b_row_old, exp_b_row_new, M)
    idx = xₙₖ + 1
    delta_log_num = log(exp_b_row_new[idx] / exp_b_row_old[idx])

    g = exp(dotprod)
    sum_old = zero(g)
    sum_new = zero(g)
    cur_g = one(g)

    for m in 1:M
        sum_old = muladd(cur_g, exp_b_row_old[m], sum_old)
        sum_new = muladd(cur_g, exp_b_row_new[m], sum_new)
        cur_g *= g
    end

    return delta_log_num - log(sum_new / sum_old)
end

"""
    logjoint_ratio_α_diag(ℓπ, state, q, α_old, α_new, α_matrix_old, α_matrix_new, πα_diag_a, πα_diag_b)

Compute log p(α_diag_new | rest) - log p(α_diag_old | rest) efficiently.
Only item q is affected since α_diag[q] = α[q, q].
"""
function logjoint_ratio_α_diag(ℓπ::T, state::GPCMState, q::Int, α_old::Float64, α_new::Float64,
    α_matrix_old::Matrix{Float64}, α_matrix_new::Matrix{Float64},
    πα_diag_a::Float64, πα_diag_b::Float64) where {T<:LogTargetDensityMGPCMManGrad}
    X = ℓπ.X
    θ = state.θ
    exp_b = state.exp_b
    N = size(X, 1)
    M = size(state.b, 2)

    # Prior ratio: InverseGamma
    prior_ratio = logpdf(InverseGamma(πα_diag_a, πα_diag_b), α_new) -
                  logpdf(InverseGamma(πα_diag_a, πα_diag_b), α_old)

    # Likelihood ratio: only item q is affected (α_diag[q] is at position α[q, q])
    k = q  # The affected item
    likelihood_ratio = zero(Float64)

    @inbounds for n in 1:N
        dotprod_old = dot(view(α_matrix_old, k, :), view(θ, n, :))
        dotprod_new = dot(view(α_matrix_new, k, :), view(θ, n, :))
        xₙₖ = X[n, k]
        likelihood_ratio += fused_loglik_update(dotprod_old, dotprod_new, xₙₖ, exp_b, k, M)
    end

    return prior_ratio + likelihood_ratio
end

"""
    offdiag_index_to_kq(i, K, Q)

Convert off-diagonal index i to (k, q) coordinates.
The off-diagonal elements are stored column-major in the lower triangle:
for q = 1:Q, for k = (q+1):K
"""
function offdiag_index_to_kq(i::Int, K::Int, Q::Int)
    c = 0
    for q in 1:Q
        for k in (q+1):K
            c += 1
            if c == i
                return (k, q)
            end
        end
    end
    error("Index $i out of bounds for off-diagonal elements")
end

"""
    logjoint_ratio_α_offdiag(ℓπ, state, i, α_old, α_new, γ_old, γ_new,
                              α_matrix_old, α_matrix_new)

Compute log p(α_offdiag_new, γ_new | rest) - log p(α_offdiag_old, γ_old | rest) efficiently.
Only the affected item k is recomputed.
"""
function logjoint_ratio_α_offdiag(ℓπ::T, state::GPCMState, i::Int,
    α_old::Float64, α_new::Float64,
    γ_old::Int, γ_new::Int,
    α_matrix_old::Matrix{Float64}, α_matrix_new::Matrix{Float64}) where {T<:LogTargetDensityMGPCMManGrad}
    X = ℓπ.X
    θ = state.θ
    exp_b = state.exp_b
    N, K = size(X)
    M = size(state.b, 2)
    Q = size(α_matrix_old, 2)

    # Prior ratio
    # γ ~ Bernoulli(0.5), so log(0.5) cancels
    # α_offdiag | γ ~ Normal(0,1) if γ=1, Dirac(0) if γ=0
    prior_ratio = zero(Float64)
    if γ_new == 1
        prior_ratio += logpdf(Normal(0, 1), α_new)
    end
    if γ_old == 1
        prior_ratio -= logpdf(Normal(0, 1), α_old)
    end

    # Find which item k is affected by this off-diagonal element
    k, _ = offdiag_index_to_kq(i, K, Q)

    # Likelihood ratio: only item k is affected
    likelihood_ratio = zero(Float64)

    @inbounds for n in 1:N
        dotprod_old = dot(view(α_matrix_old, k, :), view(θ, n, :))
        dotprod_new = dot(view(α_matrix_new, k, :), view(θ, n, :))
        xₙₖ = X[n, k]
        likelihood_ratio += fused_loglik_update(dotprod_old, dotprod_new, xₙₖ, exp_b, k, M)
    end

    return prior_ratio + likelihood_ratio
end

#endregion

#region Verification code for log-ratio functions
#=
# Uncomment to verify correctness of log-ratio functions

using Random
Random.seed!(42)

# Setup test data
N_test, K_test, M_test, Q_test = 20, 5, 3, 2

# Generate synthetic data
X_test = rand(0:(M_test-1), N_test, K_test)

# Initialize ℓπ
ℓπ_test = LogTargetDensityMGPCMManGrad(X_test, M_test, Q_test)

# Prior parameters
m = 5 / 3
v = 1 / 3
πα_diag_a = abs2(m) / v + 2
πα_diag_b = m * (πα_diag_a - 1)

# Initialize state
E_all = K_test * Q_test - (Q_test * (Q_test - 1) ÷ 2)
E_diag = Q_test
E_offdiag = E_all - E_diag

β_test = randn(K_test, M_test - 1)
θ_test = randn(N_test, Q_test)
α_diag_test = rand(InverseGamma(πα_diag_a, πα_diag_b), Q_test)
γ_test = ones(Int, E_offdiag)
α_offdiag_test = randn(E_offdiag)
b_test = zeros(K_test, M_test)
α_test = zeros(K_test, Q_test)

state_test = GPCMState(β_test, θ_test, α_diag_test, α_offdiag_test, γ_test, b_test, α_test)
β2b!(state_test.b, state_test.β)
Λ_from_diag_and_offdiag!(state_test.α, state_test.α_diag, state_test.α_offdiag, state_test.γ)

println("=== Testing log-ratio functions ===\n")

# Test 1: θ ratio
println("Test 1: θ ratio")
n_idx, q_idx = 3, 1
θ_old = state_test.θ[n_idx, q_idx]
θ_new = θ_old + 0.5

logjoint_before = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)
ratio_fast = logjoint_ratio_θ(ℓπ_test, state_test, n_idx, q_idx, θ_old, θ_new)

state_test.θ[n_idx, q_idx] = θ_new
logjoint_after = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)
state_test.θ[n_idx, q_idx] = θ_old  # restore

ratio_full = logjoint_after - logjoint_before
println("  Full computation: $ratio_full")
println("  Fast computation: $ratio_fast")
println("  Difference: $(abs(ratio_full - ratio_fast))")
@assert abs(ratio_full - ratio_fast) < 1e-10 "θ ratio mismatch!"
println("  ✓ PASSED\n")

# Test 2: β ratio
println("Test 2: β ratio")
k_idx, m_idx = 2, 1
β_old = state_test.β[k_idx, m_idx]
β_new = β_old + 0.3
b_old_copy = copy(state_test.b)

logjoint_before = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

# Compute new b
state_test.β[k_idx, m_idx] = β_new
β2b!(state_test.b, state_test.β)
b_new_copy = copy(state_test.b)
logjoint_after = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

# Restore
state_test.β[k_idx, m_idx] = β_old
β2b!(state_test.b, state_test.β)

ratio_full = logjoint_after - logjoint_before
ratio_fast = logjoint_ratio_β(ℓπ_test, state_test, k_idx, m_idx, β_old, β_new, b_old_copy, b_new_copy)

println("  Full computation: $ratio_full")
println("  Fast computation: $ratio_fast")
println("  Difference: $(abs(ratio_full - ratio_fast))")
@assert abs(ratio_full - ratio_fast) < 1e-10 "β ratio mismatch!"
println("  ✓ PASSED\n")

# Test 3: α_diag ratio
println("Test 3: α_diag ratio")
q_idx = 1
α_old = state_test.α_diag[q_idx]
α_new = α_old * 1.1
α_matrix_old = copy(state_test.α)

logjoint_before = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

state_test.α_diag[q_idx] = α_new
Λ_from_diag_and_offdiag!(state_test.α, state_test.α_diag, state_test.α_offdiag, state_test.γ)
α_matrix_new = copy(state_test.α)
logjoint_after = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

# Restore
state_test.α_diag[q_idx] = α_old
Λ_from_diag_and_offdiag!(state_test.α, state_test.α_diag, state_test.α_offdiag, state_test.γ)

ratio_full = logjoint_after - logjoint_before
ratio_fast = logjoint_ratio_α_diag(ℓπ_test, state_test, q_idx, α_old, α_new,
                                    α_matrix_old, α_matrix_new, πα_diag_a, πα_diag_b)

println("  Full computation: $ratio_full")
println("  Fast computation: $ratio_fast")
println("  Difference: $(abs(ratio_full - ratio_fast))")
@assert abs(ratio_full - ratio_fast) < 1e-10 "α_diag ratio mismatch!"
println("  ✓ PASSED\n")

# Test 4: α_offdiag ratio
println("Test 4: α_offdiag ratio")
i_idx = 1
α_old = state_test.α_offdiag[i_idx]
α_new = α_old + 0.2
γ_old = state_test.γ[i_idx]
γ_new = γ_old  # keep same γ for this test
α_matrix_old = copy(state_test.α)

logjoint_before = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

state_test.α_offdiag[i_idx] = α_new
Λ_from_diag_and_offdiag!(state_test.α, state_test.α_diag, state_test.α_offdiag, state_test.γ)
α_matrix_new = copy(state_test.α)
logjoint_after = gpcm_logjoint(state_test, ℓπ_test, πα_diag_a, πα_diag_b)

# Restore
state_test.α_offdiag[i_idx] = α_old
Λ_from_diag_and_offdiag!(state_test.α, state_test.α_diag, state_test.α_offdiag, state_test.γ)

ratio_full = logjoint_after - logjoint_before
ratio_fast = logjoint_ratio_α_offdiag(ℓπ_test, state_test, i_idx, α_old, α_new, γ_old, γ_new,
                                       α_matrix_old, α_matrix_new)

println("  Full computation: $ratio_full")
println("  Fast computation: $ratio_fast")
println("  Difference: $(abs(ratio_full - ratio_fast))")
@assert abs(ratio_full - ratio_fast) < 1e-10 "α_offdiag ratio mismatch!"
println("  ✓ PASSED\n")

println("=== All tests passed! ===")
=#
#endregion
