#region imports
# stdlib
using Random, LinearAlgebra

# Statistics
using StatsBase

# MCMC
using Turing, DynamicPPL
# using LogDensityProblems: LogDensityProblems; # is this one needed?
import AdvancedHMC, LogDensityProblems, LogDensityProblemsAD, AbstractMCMC
import Bijectors
import OnlineStatsBase

# AD
import Mooncake, ADTypes, ForwardDiff
import ChainRulesCore, ChainRulesTestUtils


# Data loading and saving

# Misc
import ProgressLogging, ProgressMeter
import Optim

import FillArrays, PDMats, CSV, LogExpFunctions
import LoopVectorization, VectorizedReduction

#endregion

#region other functions generalized partial credit model
function rescale_initial_values!(θ_init, ℓπ_full, θ_init_mult, α_init_mult)
    θ2_init = copy(θ_init)
    θ2_inits = reshape(@view(θ2_init[ℓπ_full.rθ]), ℓπ_full.N, ℓπ_full.Q)
    α2_diag_init = @view(θ2_init[ℓπ_full.rα_diag])
    α2_offdiag_init = @view(θ2_init[ℓπ_full.rα_offdiag])
    c = 1
    for q in 1:ℓπ_full.Q
        θ2_inits[:, q] .*= θ_init_mult[q]
        # α2_diag_init[q] *= α_init_mult[q]
        α2_diag_init[q] = exp(α2_diag_init[q]) * α_init_mult[q]
        for i in q+1:ℓπ_full.K
            α2_offdiag_init[c] *= α_init_mult[q]
            c += 1
        end
    end
    return θ2_init
end

function β2b(β)
    K = size(β, 1)
    M = size(β, 2) + 1
    b = similar(β, K, M)
    return β2b!(b, β)
end
function β2b!(b, β)
    b[:, 1] .= zero(eltype(β))
    for m in 2:size(b, 2), k in axes(β, 1)
        b[k, m] = b[k, m-1] + β[k, m-1]
    end
    return b
end

function b2β(b)
    K, M = size(b)
    β = similar(b, K, M - 1)
    return b2β!(β, b)
end

function b2β!(β, b)
    # Calculate the difference between adjacent steps
    for m in axes(β, 2), k in axes(b, 1)
        β[k, m] = b[k, m+1] - b[k, m]
    end
    return β
end

function simulate_gpcm(N, K, M, Q, α_diag0=nothing, γ0=nothing; rng = Random.default_rng())

    # TODO: this function (and the rest of the code)
    # should probably just use Int8?

    β = rand(rng, filldist(Normal(), K, M - 1))
    θ = rand(rng, filldist(Normal(), N, Q))

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    if isnothing(γ0)
        γ = rand(rng, Distributions.Bernoulli(0.5), E_offdiag)
    else
        length(γ0) == E_offdiag || throw(ArgumentError("γ0 must be of length $E_offdiag but had length $(length(γ0))"))
        γ = Bool.(γ0)
    end

    if isnothing(α_diag0)
        m = 5 / 3
        v = 1 / 3
        ig_a = abs2(m) / v + 2
        ig_b = m * (ig_a - 1)
        α_diag = rand(rng, InverseGamma(ig_a, ig_b), E_diag)
    else
        length(α_diag0) == E_diag || throw(ArgumentError("α_diag0 must be of length $E_diag but had length $(length(α_diag0))"))
        α_diag = α_diag0
    end

    sᵧ = Int(sum(γ))
    α_offdiag = rand(rng, SpikeAndSlabPrior(Int.(γ), filldist(Normal(), sᵧ)))

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    b = β2b(β)

    lognumerators = similar(α, M)
    probs = similar(α, M)
    X = Matrix{Int}(undef, N, K)
    for n in 1:N, k in 1:K
        for m in 1:M
            lognumerators[m] = (m - 1) * dot(view(α, k, :), view(θ, n, :)) .- b[k, m]
        end
        log_den = LogExpFunctions.logsumexp(lognumerators)
        probs .= exp.(lognumerators .- log_den)

        X[n, k] = rand(rng, Distributions.Categorical(probs)) - 1
    end

    γ_mat = Λ_from_diag_and_offdiag(ones(Int, Q), γ)

    return (
        X, (; β=β, α=α, θ=θ, α_diag=α_diag, α_offdiag=α_offdiag, γ=γ, γ_mat=γ_mat, b=b)
    )
end

function loglik_orig(X, M, α, β, θ, b)

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)
    lognumerators = similar(α, M)
    probs = similar(α, M)

    result = zero(eltype(α))
    # could be in long format?
    for n in 1:N, k in 1:K
        for m in 1:M
            lognumerators[m] = (m - 1) * dot(view(α, k, :), view(θ, n, :)) - b[k, m]
        end
        log_den = LogExpFunctions.logsumexp(lognumerators)
        probs .= exp.(lognumerators .- log_den)

        # X[n, k] ~ Categorical(probs)
        result += logpdf(Categorical(probs), X[n, k] + 1)
    end
    return result
end

function loglik_new(X, α, θ, b)

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)
    lognumerators = similar(α, M)

    result = zero(eltype(α))
    # could be in long format?
    @inbounds for n in 1:N, k in 1:K
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end
        for m in 1:M
            lognumerators[m] = (m - 1) * dotprod - b[k, m]
        end

        log_den = LogExpFunctions.logsumexp(lognumerators)
        # m = maximum(lognumerators)
        # log_den = m + log(sum(x-> exp(x - m), lognumerators))
        logprob = lognumerators[X[n, k]+1] - log_den

        # X[n, k] ~ Categorical(probs)
        result += logprob
    end
    return result
end

helper(k, dotprod, b, M) = LogExpFunctions.logsumexp((m - 1) * dotprod - b[k, m] for m in 1:M)
function loglik_new2(X, α, θ, b)

    # best single threaded one, no allocations

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)

    result = zero(eltype(α))
    # could be in long format?
    @inbounds for n in 1:N, k in 1:K
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]
        log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
        logprob = log_num - log_den

        # X[n, k] ~ Categorical(probs)
        result += logprob
    end
    return result
end

function loglik_new4(X, α, θ, b)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    N, K = size(X)
    M = size(b, 2) # isn't this wrong!?!? at least it is in general?
    # @show M
    Q = size(α, 2)

    T = promote_type(eltype(α), eltype(θ), eltype(b))
    result = zero(T)
    helper_mem = Vector{T}(undef, M)
    # could be in long format?
    # @inbounds for n in 1:N, k in 1:K
    @inbounds for k in 1:K, n in 1:N
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        # log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
        # (k == 1 || k == 10) && n == 1 && @show n, k, logprob, log_num, log_den, helper_mem
    end
    return result
end

# same as the above but for a specific k
function loglik_new4(X, α, θ, b, k)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    N = size(X, 1)
    M = size(b, 2) # isn't this wrong!?!? at least it is in general?
    Q = size(α, 2)

    T = promote_type(eltype(α), eltype(θ), eltype(b))
    result = zero(T)
    helper_mem = Vector{T}(undef, M)
    # could be in long format?
    # @inbounds for n in 1:N, k in 1:K
    # @inbounds
    for n in 1:N
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
    end
    return result
end

# same as the above but for a specific n
# also expects that θ is a vector instead of an entire matrix
function loglik_new4_θ(X, α, θ, b, n)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    K = size(X, 2)
    M = size(b, 2) # isn't this wrong!?!? at least it is in general?
    Q = size(α, 2)

    T = promote_type(eltype(α), eltype(θ), eltype(b))
    result = zero(T)
    helper_mem = Vector{T}(undef, M)

    for k in 1:K

        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
    end
    return result
end

function loglik_new5(X, α, θ, b)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)

    result = zero(eltype(α))
    helper_mem = zeros(eltype(α), M) #similar(α, M)
    dotprods = similar(α, N)
    # could be in long format?
    @inbounds for k in 1:K

        # dotprods = α[k, :]' * θ
        LinearAlgebra.mul!(dotprods, θ, view(α, k, :))

        for n in 1:N

            dotprod = dotprods[n]
            xₙₖ = X[n, k]
            log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

            # log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
            for m in 1:M
                helper_mem[m] = (m - 1) * dotprod - b[k, m]
            end
            max_helper = maximum(helper_mem)
            log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))


            logprob = log_num - log_den

            result += logprob
        end
    end
    return result
end

function loglik_new5(X, α, θ, b, helper_mem, dotprods)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)

    result = zero(eltype(α))
    # helper_mem = similar(α, M)
    # dotprods = similar(α, N)
    # helper_mem = StaticArrays@MVector zeros(eltype(α), M)
    # could be in long format?
    @inbounds for k in 1:K

        # dotprods = α[k, :]' * θ
        LinearAlgebra.mul!(dotprods, θ, view(α, k, :))

        for n in 1:N

            dotprod = dotprods[n]
            xₙₖ = X[n, k]
            log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

            # log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
            for m in 1:M
                helper_mem[m] = (m - 1) * dotprod - b[k, m]
            end
            max_helper = maximum(helper_mem)

            log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))
            # log_den = max_helper
            # for m in 1:M
            #     log_den += exp(helper_mem[m] - max_helper)
            # end

            logprob = log_num - log_den

            result += logprob
        end
    end
    return result
end

function loglik_new3(X, α::AbstractMatrix{T}, θ, b) where T

    # good multi threaded one, does allocations due to tasks

    N, K = size(X)
    M = size(b, 2)
    Q = size(α, 2)

    # tlv = OhMyThreads.TaskLocalValue{Vector{T}}(() -> Vector{T}(undef, M))
    # result = zero(eltype(α))
    # could be in long format?
    result = OhMyThreads.tmapreduce(+, 1:N*K) do nk
        # result = mapreduce(+, 1:N*K) do nk
        # @inbounds begin
        n, k = fldmod1(nk, K)
        # @show nk, n, k/
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]
        log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)

        # helper_mem = tlv[]
        # for m in 1:M
        #     helper_mem[m] = (m - 1) * dotprod - b[k, m]
        # end
        # max_helper = maximum(helper_mem)
        # log_den = max_helper + log(sum(x-> exp(x - max_helper), helper_mem))
        logprob = log_num - log_den

        return logprob
        # end
    end
    return result
end

function loglik_new4_long(X_vec, p_idx, i_idx, α, θ, b)

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD

    M = size(b, 2)
    Q = size(α, 2)

    result = zero(eltype(α))
    helper_mem = similar(α, M)
    @inbounds for o in eachindex(X)

        n = p_idx[o]
        k = i_idx[o]

        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X_vec[o]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        # log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
    end
    return result
end

function log_prior(θall, p)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag

    πβ = filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    πθ = filldist(MvNormal(FillArrays.Zeros(N), I), Q)
    πα_offdiag = MvNormal(FillArrays.Zeros(E_offdiag), I)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)
    πα_diag = filldist(InverseGamma(ig_a, ig_b), E_diag)

    β = reshape(@view(θall[rβ]), K, M - 1)
    b = β2b(β)

    θ = reshape(@view(θall[rθ]), N, Q)
    α_offdiag = @view(θall[rα_offdiag])
    α_diag0 = @view(θall[rα_diag])

    bπα_offdiag = Bijectors.bijector(πα_diag)
    α_diag, ladj = Bijectors.with_logabsdet_jacobian(Bijectors.inverse(bπα_offdiag), α_diag0)

    return ladj + logpdf(πβ, β) +
           logpdf(πθ, θ) +
           logpdf(πα_offdiag, α_offdiag) +
           logpdf(πα_diag, α_diag)

end
grad_log_prior_manual(θall, p, isβnotb=true) = grad_log_prior_manual!(similar(θall), θall, p, isβnotb)
function grad_log_prior_manual!(gradient, θall, p, isβnotb=true)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag

    πβ = p.πβ
    πθ = p.πθ
    πα_offdiag = p.πα_offdiag
    πα_diag = p.πα_diag
    inv_bπα_diag = p.inv_bπα_diag

    if isβnotb
        # πβ        = filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
        β = reshape(@view(θall[rβ]), K, M - 1)
        b = β2b(β)
    else
        chol_Σβ = UnitUpperTriangular(ones(M - 1, M - 1))
        Σβ = chol_Σβ * chol_Σβ'
        πβ = filldist(MvNormal(FillArrays.Zeros(M - 1), Σβ), K)

        b = hcat(zeros(K), reshape(@view(θall[rβ]), K, M - 1))
    end


    θ = reshape(@view(θall[rθ]), N, Q)
    α_offdiag = @view(θall[rα_offdiag])
    α_diag0 = @view(θall[rα_diag])

    # πβ = filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    # πθ = filldist(MvNormal(FillArrays.Zeros(N), I), Q)
    # πα_offdiag = MvNormal(FillArrays.Zeros(E_offdiag), I)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)
    # πα_diag = filldist(InverseGamma(ig_a, ig_b), E_diag)

    # could avoid computing the jacobian here
    α_diag, ladj = Bijectors.with_logabsdet_jacobian(inv_bπα_diag, α_diag0)

    if isβnotb
        for (rβᵢ, βᵢ) in zip(rβ, vec(β))
            # gradient[rβᵢ] = Distributions.gradlogpdf(Normal(), βᵢ)
            gradient[rβᵢ] = -βᵢ
        end
    else
        # compute gradient of b by applying the inverse transformation
        # β = reshape(θ_all0[rβ], K, M-1)
        # g0 = Distributions.gradlogpdf.(Normal(), vec(β))
        # b0 = β2b(β)
        # b1 = hcat(zeros(K), reshape(θ_all1[rβ], K, M-1))
        # b1 ≈ b0
        # g1 = Distributions.gradlogpdf.(Normal(), vec(b1[:, 2:end] / chol_Σβ))
        # g0 ≈ g1
        # g1 ≈ -vec(b1[:, 2:end] / chol_Σβ)
        # gradient[rβ] = g1
        # gradient[rβ] = -vec(b1[:, 2:end] / chol_Σβ)
        # reshape(gradient[rβ], K, M-1) ≈ b1[:, 2:end] / chol_Σβ
        # b1b = b1[:, 2:end]
        # rdiv!(b1b, chol_Σβ)
        # g1 ≈ -vec(b1b)

        # optimized version
        gradient_β = @view(gradient[rβ])
        copyto!(gradient_β, vec(@view(b[:, 2:end])))
        rdiv!(reshape(gradient_β, K, M - 1), chol_Σβ)
        gradient_β .*= -one(eltype(gradient_β))
        # gradient_β ≈ g1

    end
    # let's assume a standard normal for now
    if πθ.dists.value isa ZeroMeanIsoNormal
        for (i, j) in enumerate(rθ)
            gradient[j] = -θ[i]
        end
    else
        from = 1
        to = N
        for θd in eachcol(θ)

            gradient[rθ[from:to]] = Distributions.gradlogpdf(πθ.dists.value, θd)
            from += N
            to += N
        end
    end

    # stack(i-> Distributions.gradlogpdf(πθ.dists.value, view(θ, :, i)), CartesianIndices(πθ.dists.axes))

    # gradient[rβ] = sum(βᵢ -> Distributions.gradlogpdf(Normal(), βᵢ), β)
    # gradient[rθ] = Distributions.gradlogpdf(πθ, θ)
    if πα_offdiag isa ZeroMeanIsoNormal
        for (i, j) in enumerate(rα_offdiag)
            gradient[j] = -α_offdiag[i]
        end
    else
        gradient[rα_offdiag] = Distributions.gradlogpdf(πα_offdiag, α_offdiag)
    end

    for c in eachindex(α_diag)
        gradient[rα_diag[c]] = -ig_a .+ ig_b ./ α_diag[c]
    end

    return gradient#logdens

end

function grad_log_prior_manual!(gradient, β, θ, α_offdiag, α_diag, p)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag

    πβ = p.πβ
    πθ = p.πθ
    πα_offdiag = p.πα_offdiag
    πα_diag = p.πα_diag
    inv_bπα_diag = p.inv_bπα_diag


    for (rβᵢ, βᵢ) in zip(rβ, vec(β))
        # gradient[rβᵢ] = Distributions.gradlogpdf(Normal(), βᵢ)
        gradient[rβᵢ] = -βᵢ
    end

    # let's assume a standard normal for now
    if πθ.dists.value isa ZeroMeanIsoNormal
        for (i, j) in enumerate(rθ)
            gradient[j] = -θ[i]
        end
    else
        from = 1
        to = N
        for θd in eachcol(θ)

            gradient[rθ[from:to]] = Distributions.gradlogpdf(πθ.dists.value, θd)
            from += N
            to += N
        end
    end

    if πα_offdiag isa ZeroMeanIsoNormal
        for (i, j) in enumerate(rα_offdiag)
            gradient[j] = -α_offdiag[i]
        end
    else
        gradient[rα_offdiag] = Distributions.gradlogpdf(πα_offdiag, α_offdiag)
    end

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)
    for c in eachindex(α_diag)
        gradient[rα_diag[c]] = -ig_a + ig_b / α_diag[c]
    end

    return gradient

end

struct LogTargetDensityMGPCM
    dim::Int
    X::Matrix{Int}
    N::Int
    K::Int
    M::Int
    Q::Int
    E_all::Int
    E_diag::Int
    E_offdiag::Int
    rβ::UnitRange{Int}
    rθ::UnitRange{Int}
    rα_offdiag::UnitRange{Int}
    rα_diag::UnitRange{Int}
    what::Symbol
end
function LogTargetDensityMGPCM(X::Matrix{Int}, M::Int, Q::Int, what::Symbol=:both)
    N, K = size(X)
    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ
    dim = K * (M - 1) + N * Q + E_all

    from, to = 1, K * (M - 1)
    rβ = from:to

    from = to + 1
    to += N * Q
    rθ = from:to

    from = to + 1
    to += E_offdiag
    rα_offdiag = from:to

    from = to + 1
    to += E_diag
    rα_diag = from:to

    return LogTargetDensityMGPCM(dim, X, N, K, M, Q, E_all, E_diag, E_offdiag, rβ, rθ, rα_offdiag, rα_diag, what)
end
# Log density of a standard multivariate normal distribution
function LogDensityProblems.logdensity(p::LogTargetDensityMGPCM, θall)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag
    what = p.what

    πβ = filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    πθ = filldist(MvNormal(FillArrays.Zeros(N), I), Q)
    πα_offdiag = MvNormal(FillArrays.Zeros(E_offdiag), I)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)
    πα_diag = filldist(InverseGamma(ig_a, ig_b), E_diag)

    β = reshape(@view(θall[rβ]), K, M - 1)
    b = β2b(β)

    θ = reshape(@view(θall[rθ]), N, Q)
    α_offdiag = @view(θall[rα_offdiag])
    α_diag0 = @view(θall[rα_diag])

    bπα_offdiag = Bijectors.bijector(πα_diag)
    α_diag, ladj = Bijectors.with_logabsdet_jacobian(Bijectors.inverse(bπα_offdiag), α_diag0)
    # α_diag, ladj = Bijectors.with_logabsdet_jacobian(πα_diag, α_diag0)


    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    result = zero(eltype(θall))


    add_prior = what === :prior || what === :both
    add_loglik = what === :loglik || what === :both

    if add_prior
        result += ladj

        result += logpdf(πβ, β)
        result += logpdf(πθ, θ)
        result += logpdf(πα_offdiag, α_offdiag)
        result += logpdf(πα_diag, α_diag)
        # if eltype(β) <: AbstractFloat
        #     @show ladj, logpdf(πβ, β), logpdf(πθ, θ), logpdf(πα_offdiag, α_offdiag), logpdf(πα_diag, α_diag)
        # end
    end

    # TODO: put this in the struct itself
    if add_loglik
        result += loglik_new4(p.X, α, θ, b)
    end
    return result
end
LogDensityProblems.dimension(p::LogTargetDensityMGPCM) = p.dim
# Declare that the log density function is defined
function LogDensityProblems.capabilities(::Type{LogTargetDensityMGPCM})
    return LogDensityProblems.LogDensityOrder{0}()
end

struct LogTargetDensityMGPCMManGrad{Tπβ,Tπθ,Tπα_offdiag,Tπα_diag,Tbα_diag}
    dim::Int
    X::Matrix{Int}
    N::Int
    K::Int
    M::Int
    Q::Int
    E_all::Int
    E_diag::Int
    E_offdiag::Int
    rβ::UnitRange{Int}
    rθ::UnitRange{Int}
    rα_offdiag::UnitRange{Int}
    rα_diag::UnitRange{Int}
    # TODO: these two could be @MVector? that might be a little bit faster
    helper_grad_M::Vector{Float64}
    helper_grad_M2::Vector{Float64}
    helper_grad_NK::Matrix{Float64}
    helper_grad_K_maxMQ::Matrix{Float64}
    chol_Σβ::UnitUpperTriangular{Float64,Matrix{Float64}}
    b::Matrix{Float64}
    α::Matrix{Float64}
    α_diag::Vector{Float64}
    πβ::Tπβ
    πθ::Tπθ
    πα_offdiag::Tπα_offdiag
    πα_diag::Tπα_diag
    inv_bπα_diag::Tbα_diag
    category_counts::Matrix{Int}
    A::Matrix{Float64}
    B::Matrix{Float64}
    C::Matrix{Float64}
    gradient::Vector{Float64}
end

function LogTargetDensityMGPCMManGrad(X::Matrix{Int}, M::Int, Q::Int)
    N, K = size(X)
    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ
    dim = K * (M - 1) + N * Q + E_all

    from, to = 1, K * (M - 1)
    rβ = from:to

    from = to + 1
    to += N * Q
    rθ = from:to

    from = to + 1
    to += E_offdiag
    rα_offdiag = from:to

    from = to + 1
    to += E_diag
    rα_diag = from:to

    helper_grad_M = Vector{Float64}(undef, M)
    helper_grad_M2 = Vector{Float64}(undef, M - 1)#log.(0:M-1)
    helper_grad_NK = Matrix{Float64}(undef, N, K)
    helper_grad_K_maxMQ = Matrix{Float64}(undef, K, max(M - 1, Q))
    b = Matrix{Float64}(undef, K, M)
    α_diag = Vector{Float64}(undef, Q)
    α = Matrix{Float64}(undef, K, Q)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)
    πα_diag = filldist(InverseGamma(ig_a, ig_b), E_diag)
    inv_bπα_diag = Bijectors.inverse(Bijectors.bijector(πα_diag))

    πβ = filldist(MvNormal(FillArrays.Zeros(M - 1), I), K)
    πθ = filldist(MvNormal(FillArrays.Zeros(N), I), Q)
    πα_offdiag = MvNormal(FillArrays.Zeros(E_offdiag), I)
    chol_Σβ = UnitUpperTriangular(ones(M - 1, M - 1))

    category_counts = zeros(Int, K, M - 1)
    for k in axes(X, 2)
        for n in axes(X, 1)
            if X[n, k] > 0
                category_counts[k, X[n, k]] += 1
            end
        end
    end

    A = Matrix{Float64}(undef, N, M)
    # TODO: these could just be vectors?
    B = Matrix{Float64}(undef, N, 1)
    C = Matrix{Float64}(undef, N, 1)

    gradient = Vector{Float64}(undef, dim)
    return LogTargetDensityMGPCMManGrad(dim, X, N, K, M, Q, E_all, E_diag, E_offdiag,
        rβ, rθ, rα_offdiag, rα_diag, helper_grad_M, helper_grad_M2, helper_grad_NK, helper_grad_K_maxMQ,
        chol_Σβ, b, α, α_diag, πβ, πθ, πα_offdiag, πα_diag, inv_bπα_diag, category_counts, A, B, C, gradient)
end

function LogDensityProblems.logdensity(p::LogTargetDensityMGPCMManGrad, θall, what::Symbol=:both)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag

    chol_Σβ = p.chol_Σβ
    b = p.b
    α = p.α
    α_diag = p.α_diag
    # prior/ bijectors
    πβ = p.πβ
    πθ = p.πθ
    πα_offdiag = p.πα_offdiag
    πα_diag = p.πα_diag
    inv_bπα_diag = p.inv_bπα_diag

    β = reshape(@view(θall[rβ]), K, M - 1)
    mul!(view(b, :, 2:M), β, chol_Σβ) # approach 3

    θ = reshape(@view(θall[rθ]), N, Q)
    α_offdiag = @view(θall[rα_offdiag])
    α_diag0 = @view(θall[rα_diag])

    # α_diag, ladj = Bijectors.with_logabsdet_jacobian(inv_bπα_diag, α_diag0)
    ladj = sum(α_diag0)
    α_diag .= exp.(α_diag0)

    # α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)
    Λ_from_diag_and_offdiag!(α, α_diag, α_offdiag)

    logdens = zero(eltype(θall))

    add_prior = what === :prior || what === :both
    add_loglik = what === :loglik || what === :both
    if add_prior

        logdens += ladj
        logdens += logpdf(πβ, β')
        logdens += logpdf(πθ, θ)
        logdens += logpdf(πα_offdiag, α_offdiag)
        logdens += logpdf(πα_diag, α_diag)

    end

    if add_loglik
        logdens += loglik_new4(p.X, α, θ, b)
    end

    return logdens
end

function LogDensityProblems.logdensity_and_gradient(p::LogTargetDensityMGPCMManGrad, θall, what::Symbol=:both)

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q
    E_all = p.E_all
    E_diag = p.E_diag
    E_offdiag = p.E_offdiag
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag

    # these things allocate and can be put into the struct
    chol_Σβ = p.chol_Σβ
    b = p.b
    α = p.α
    α_diag = p.α_diag
    # prior/ bijectors
    πβ = p.πβ
    πθ = p.πθ
    πα_offdiag = p.πα_offdiag
    πα_diag = p.πα_diag
    # inv_bπα_diag= p.inv_bπα_diag

    β = reshape(@view(θall[rβ]), K, M - 1)
    mul!(view(b, :, 2:M), β, chol_Σβ) # approach 3

    θ = reshape(@view(θall[rθ]), N, Q)
    α_offdiag = @view(θall[rα_offdiag])
    α_diag0 = @view(θall[rα_diag])

    # α_diag, ladj = Bijectors.with_logabsdet_jacobian(inv_bπα_diag, α_diag0)
    ladj = sum(α_diag0)
    α_diag .= exp.(α_diag0)

    # α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)
    Λ_from_diag_and_offdiag!(α, α_diag, α_offdiag)

    logdens = zero(eltype(θall))
    # gradient = zeros(eltype(θall), length(θall))
    gradient = p.gradient
    fill!(gradient, zero(eltype(gradient)))

    add_prior = what === :prior || what === :both
    add_loglik = what === :loglik || what === :both
    # add prior contribution to gradient
    if add_prior
        logdens = ladj
        logdens += logpdf(πβ, β')
        logdens += logpdf(πθ, θ)
        logdens += logpdf(πα_offdiag, α_offdiag)
        logdens += logpdf(πα_diag, α_diag)
        # @show ladj, logpdf(πβ, β'), logpdf(πθ, θ), logpdf(πα_offdiag, α_offdiag), logpdf(πα_diag, α_diag)
        # a bit weird to pass θall here?
        # grad_log_prior_manual!(gradient, θall, p, true)
        grad_log_prior_manual!(gradient, β, θ, α_offdiag, α_diag, p)
    end

    # add loglikelihood contribution to gradient
    if add_loglik
        # logdens += grad_log_lik_manual!(gradient, p, α, θ, b)
        logdens += grad_log_lik_manual_vect!(gradient, p, α, θ, b)

        # these checks only works when add_prior = false
        # ref = loglik_new4(p.X, α, θ, b)
        # @assert ref == logdens
        # grad_θ_man, grad_α_man, grad_b_man = manual_gradient_loglik4(p.X, α, θ, b)
        # @assert gradient[rθ] ≈ grad_θ_man
        # @assert reshape(gradient[rβ], K, M-1) ≈ reshape(grad_b_man[K+1:end], K, M-1)*UnitLowerTriangular(ones(M - 1, M - 1))
        # idx_diag = diagind(reshape(grad_α_man, K, Q))
        # idx_belowdiag = findall(isone, vec(tril(ones(Int, K, Q), -1)))
        # @assert gradient[rα_diag]   ≈ grad_α_man[idx_diag] .* α[idx_diag]
        # @assert gradient[rα_offdiag]≈ grad_α_man[idx_belowdiag]

    end

    return logdens, gradient
end
LogDensityProblems.dimension(p::LogTargetDensityMGPCMManGrad) = p.dim
# Declare that the log density function and gradient are available
function LogDensityProblems.capabilities(::Type{LogTargetDensityMGPCMManGrad{Tπβ,Tπθ,Tπα_offdiag,Tπα_diag,Tbα_diag}}) where {Tπβ,Tπθ,Tπα_offdiag,Tπα_diag,Tbα_diag}
    return LogDensityProblems.LogDensityOrder{1}()
end

function grad_log_lik_manual!(gradient, p::LogTargetDensityMGPCMManGrad, α, θ, b, needsrmul::Bool=true, needsα_mul::Bool=true)

    X = p.X
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag
    helper_mem = p.helper_grad_M
    # helper_mem2           = p.helper_grad_M2
    helper_result = p.helper_grad_NK
    helper_grad_K_maxMQ = p.helper_grad_K_maxMQ

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q

    grad_b = view(helper_grad_K_maxMQ, :, 1:M-1)
    fill!(grad_b, zero(eltype(helper_grad_K_maxMQ)))
    # grad_b = reshape(@view(gradient[rβ]), K, M - 1)
    # fill!(grad_b, zero(eltype(gradient)))

    loglik = zero(eltype(gradient))

    # exp.(helper_mem2M2) ≈ 0:M-1

    # could be in long format?
    # @inbounds for n in 1:N, k in 1:K
    # @inbounds

    @inbounds for k in 1:K, n in 1:N

        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        for m in 1:M
            helper_mem[m] = muladd(m - 1, dotprod, -b[k, m])
        end
        log_den = LogExpFunctions.logsumexp(helper_mem)

        loglik += helper_mem[xₙₖ+1] - log_den

        LogExpFunctions.softmax!(helper_mem, helper_mem)
        LoopVectorization.@turbo for m in 1:M-1
            grad_b[k, m] += helper_mem[m+1]
        end
        if xₙₖ > zero(xₙₖ)
            grad_b[k, xₙₖ] -= 1
        end
        logprob = xₙₖ - sum(i -> i * helper_mem[i+1], 1:M-1)

        helper_result[n, k] = logprob

        #=
                xₙₖ = X[n, k]

                # log_num = xₙₖ * dotprod - b[k, xₙₖ + 1]
                # for m in 1:M
                #     # helper_mem[m] = (m - 1) * dotprod - b[k, m]
                #     helper_mem[m] = muladd(m - 1, dotprod, -b[k, m])
                # end
                log_num = muladd(xₙₖ, dotprod, -b[k, xₙₖ + 1])
                for m in 1:M
                    helper_mem[m] = muladd(m - 1, dotprod, -b[k, m])
                end

                log_den = LogExpFunctions.logsumexp(helper_mem)
                loglik += log_num - log_den


                # helper_mem == 0:M-1 .* dotprod .- b[k, m]
                # max_helper = maximum(helper_mem)
                # log_den = zero(max_helper)
                # LoopVectorization.@turbo for m in 1:M
                #     log_den += exp(helper_mem[m] - max_helper)
                # end
                # log_den = max_helper + log(log_den)
                # log_den0  = VectorizedReduction.vlogsumexp(helper_mem)
                # log_num20 = VectorizedReduction.vlogsumexp(helper_mem .+ helper_mem2)

                # log_den ≈ log(sum(exp, 0:M-1 .* dotprod .- b[k, m]))

                # log_den = max_helper + log(LoopVectorization.vsum(x-> exp(x - max_helper), helper_mem))
                # log_den = LogExpFunctions.logsumexp(helper_mem)

                # TODO: this is almost correct, v0 is not numerially accurate when it's the first entry
                # becaue that one is ignored for log_num2
                # so there we need so better value. Perhaps two loops would just be better to
                # compute both maximum and values at the same time.
                # helper_mem0 = copy(helper_mem)
        #=
                v0 = maximum(helper_mem)
                log_den  = zero(v0)
                log_num2 = zero(v0)
                for m in 1:M
                    val = exp(helper_mem[m] - v0)
                    log_den  += val
                    log_num2 += (m - 1) * val
                    helper_mem[m] = val # overwrite helper_mem here so we can reuse it for grad_b
                end
                log_den  = v0 + log(log_den)
                log_num2 = v0 + log(log_num2)
        =#
                log_den = LogExpFunctions.logsumexp(helper_mem)
                # log_num2 = LogExpFunctions.logsumexp(helper_mem .+ helper_mem2)
                # v0 = maximum(helper_mem)
                # helper_mem .= exp.(helper_mem .- v0)

                loglik += log_num - log_den
                # everything above matches the usual loglikelihood computation
                # (k == 1 || k == 10) && n == 1 && @show n, k, loglik, log_num, log_den, helper_mem

                # exp.(helper_mem[2:M] .- log_den)
                # exp.(helper_mem[2:M] .- v0) * exp(-log_den + v0)

                # corr = exp(v0 - log_den)
                # LoopVectorization.@turbo for m in 1:M-1
                #     grad_b[k, m] += helper_mem[m+1] * corr
                # end
                LoopVectorization.@turbo for m in 1:M-1
                    grad_b[k, m] += exp(helper_mem[m+1] - log_den)
                end
                if xₙₖ > zero(xₙₖ)
                    grad_b[k, xₙₖ] -= 1
                end
                # grad_b[k, xₙₖ + 1] -= 1

                # for m in 1:M
                #     grad_b[k, m] += exp(helper_mem[m] - log_den)
                # end
                # grad_b[k, xₙₖ + 1] -= 1



                # for m in 1:M
                #     # helper_mem[m] += log(m - 1)
                #     helper_mem[m] += helper_mem2M2[m]
                # end
                # log_num2 = VectorizedReduction.vlogsumexp(helper_mem)

                # max_helper2 = maximum(helper_mem)
                # log_num = max_helper2 + log(sum(x-> exp(x - max_helper2), helper_mem))
                # log_num = LogExpFunctions.logsumexp(helper_mem)
                # log_num = zero(max_helper2)
                # LoopVectorization.@turbo for m in 1:M
                #     log_num += exp(helper_mem[m] - max_helper2)
                # end
                # log_num = max_helper2 + log(log_num)
        # Infiltrator.@infiltrate


                # logprob = xₙₖ - exp(log_num2 - log_den)

                # simplificiation of the above TODO: no need to compute log_num2 at all!!!
                # This changes everything!
                # no need for helper_mem2 at all!
                # also isn't grad_b easily computed with the softmax version?
                LogExpFunctions.softmax!(helper_mem, helper_mem)
                logprob = xₙₖ - sum(i-> i * helper_mem[i+1], 1:M-1)

                helper_result[n, k] = logprob
        =#
    end



    # account for transformation (chain rule), can also be done without allocations
    # needsrmul && rmul!(grad_b, UnitLowerTriangular(ones(M - 1, M - 1))) # could be p.chol_Σβ'
    needsrmul && rmul!(grad_b, p.chol_Σβ')
    for (i, j) in enumerate(rβ)
        gradient[j] += grad_b[i]
    end
    # copyto!(@view(gradient[rβ]), vec(grad_b))

    grad_θ = reshape(@view(gradient[rθ]), N, Q)
    mul!(grad_θ, helper_result, α, true, true)

    # not 100% sure if temp_grad_α is needed, we can also do this column by column with a loop or so.
    temp_grad_α = view(helper_grad_K_maxMQ, :, 1:Q)
    mul!(temp_grad_α, helper_result', θ)
    c1, c2 = first(rα_diag), first(rα_offdiag)
    for q in 1:Q
        for k in 1:K
            if q == k
                # multiply with α[k, q] because of the chain rule, originally α is exp transformed.
                gradient[c1] += temp_grad_α[k, q] * α[k, q]
                c1 += 1
            elseif k > q
                # @show k, q, gradient[c2]
                gradient[c2] += temp_grad_α[k, q]
                c2 += 1
            end
        end
    end

    return loglik
end

function custom_maximum_lv!(C, A)
    LoopVectorization.@tturbo for n in axes(A, 1)
        C[n] = A[n, 1]
        for m in 2:size(A, 2)
            C[n] = max(C[n], A[n, m])
        end
    end
    C
end
# A = randn(10000, 36);
# C = similar(A, size(A, 1))
# C2 = similar(A, size(A, 1))
# custom_maximum_lv!(C2, A) ≈ maximum(A, dims = 2)
# @btime maximum!($C, $A);
# @btime Base.FastMath.maximum!_fast($C, $A);
# @btime custom_maximum_lv!($C, $A);

function A_mul_B!(C, A, B)
    LoopVectorization.@turbo for n ∈ LoopVectorization.indices((C, B), 2), m ∈ LoopVectorization.indices((C, A), 1)
        Cmn = zero(eltype(C))
        for k ∈ LoopVectorization.indices((A, B), (2, 1))
            Cmn += A[m, k] * B[k, n]
        end
        C[m, n] = Cmn
    end
end
function A_mul_B!(C, A, B, col_indices_A::Vector{Int})
    LoopVectorization.@turbo for n ∈ LoopVectorization.indices((C, B), 2), m ∈ LoopVectorization.indices(C, 1)
        Cmn = zero(eltype(C))
        # for k ∈ LoopVectorization.indices((A, B), (2,1))
        for k ∈ LoopVectorization.indices(B, 1)
            Cmn += A[k, col_indices_A[m]] * B[k, n]
        end
        C[m, n] = Cmn
    end
end


function At_mul_B_col_indices_A_eq_2toM(C::AbstractVecOrMat, A::AbstractMatrix, B::AbstractMatrix)
    # implies that col_indices_A is 2:M
    LoopVectorization.@turbo for m ∈ LoopVectorization.indices((C,), 1)
        Cm = zero(eltype(C))
        for k ∈ LoopVectorization.indices((A, B), (1, 1))
            Cm += A[k, m+1] * B[k]  # m+1 because A[:,2:M]
        end
        C[m] = Cm
    end
end
# N, M = 10000, 5
# A = randn(N, M);
# B = randn(N, 1);
# C1 = similar(A, M - 1, 1)
# C2 = similar(A, M - 1, 1)
# mul!(C1, view(A, :, 2:M)', B)
# At_mul_B_col_indices_A_eq_2toM(C2, A, B)
# C1[3] ≈ sum(A[:, 4] .* B)
# @assert C1 ≈ C2
# @benchmark mul!($C1, $view($A, :, 2:$M)', $B)
# @benchmark At_mul_B_col_indices_A_eq_2toM($C2, $A, $B)
# NOTE: the difference with using a vector is quite big!
# B3 = B[:, 1]
# C3 = similar(A, M - 1)
# @benchmark mul!($C3, $view($A, :, 2:$M)', $B3)


function A_mul_B_B_eq_0toMsub1!(C::AbstractMatrix, A::AbstractMatrix)
    # implies that B is 0:M-1
    LoopVectorization.@tturbo for m ∈ LoopVectorization.indices((C, A), 1)
        Cm = zero(eltype(C))
        for k ∈ LoopVectorization.indices((A,), (2,))
            Cm += A[m, k] * (k - 1)
        end
        C[m] = Cm
    end
end
# N, M = 10000, 5
# A = randn(N, M);
# C1 = similar(A, size(A, 1))
# C2 = similar(A, size(A, 1), 1)
# mul!(C1, A, 0:M-1)
# A_mul_B_B_eq_0toMsub1!(C2, A)
# @assert C1 ≈ C2
# @benchmark mul!($C1, $A, 0:$M-1)
# @benchmark A_mul_B_B_eq_0toMsub1!($C2, $A)

# A_mul_B!(C, A, collect(0:M-1))
# C2 = similar(C)
# A_mul_B_B_eq_0toMsub1!(C2, A)
# C2 ≈ C

function A_mul_B_test!(C, A, B, col_indices_A::Vector{Int})
    for n ∈ LoopVectorization.indices((C, B), 2), m ∈ LoopVectorization.indices(C, 1)
        Cmn = zero(eltype(C))
        # for k ∈ LoopVectorization.indices((A, B), (2,1))
        for k ∈ LoopVectorization.indices(B, 1)
            Cmn += A[k, col_indices_A[m]] * B[k, n]
        end
        C[m, n] = Cmn
    end
end


function grad_log_lik_manual_vect!(gradient, p::LogTargetDensityMGPCMManGrad, α, θ, b, needsrmul::Bool=true, needsα_mul::Bool=true)

    X = p.X
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag
    # TODO: these allocations can be omitted
    # helper_mem            = p.helper_grad_M
    # helper_mem2           = p.helper_grad_M2
    helper_result = p.helper_grad_NK
    helper_grad_K_maxMQ = p.helper_grad_K_maxMQ
    category_counts = p.category_counts
    A = p.A
    B = p.B
    C = p.C

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q

    grad_b = view(helper_grad_K_maxMQ, :, 1:M-1)
    fill!(grad_b, zero(eltype(helper_grad_K_maxMQ)))

    loglik = zero(eltype(gradient))

    grad_b .-= category_counts

    @inbounds for k in 1:K

        A_mul_B!(B, θ, view(α, k, :))

        # TODO: shouldn't this be -b[k, 1] b[k, 1] is zero so it doesn't matter at the moment but in general it would
        fill!(view(A, :, 1), b[k, 1])
        LoopVectorization.@tturbo for m in 2:M, n in 1:N
            A[n, m] = (m - 1) * B[n] - b[k, m]
        end

        # log_num_sum = sum(A[n, X[n, k] + 1] for n in axes(A, 1))
        # log_num_sum = LoopVectorization.vmapreduce((An, Xnk) -> An[Xnk + 1], +, eachrow(A), view(X, :, k))
        # NOTE: this appears to be faster than sum(<generator>) but only when N ~ 50_000
        # the speedup comes from the threading of the loop
        log_num_sum = zero(eltype(A))
        LoopVectorization.@tturbo for n in LoopVectorization.indices(A, 1)
            log_num_sum += A[n, X[n, k]+1]
        end

        custom_maximum_lv!(C, A)
        sumC = LoopVectorization.vsum(C)
        # sumC = LoopVectorization.vtsum(C)

        fill!(B, zero(eltype(B)))
        LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
            A[n, m] = exp(A[n, m] - C[n])
            B[n] += A[n, m]
        end
        sumB = LoopVectorization.vsum(log, B)
        # sumB = VectorizedReduction.vtsum(log, B)

        loglik += log_num_sum - sumC - sumB

        LoopVectorization.@tturbo for n in 1:N
            Asum = zero(eltype(A))
            for m in 1:M-1
                Asum += m * A[n, m+1]
                grad_b[k, m] += A[n, m+1] / B[n]
            end
            helper_result[n, k] = X[n, k] - Asum / B[n]
        end

    end
    # account for transformation (chain rule), can also be done without allocations
    # needsrmul && rmul!(grad_b, UnitLowerTriangular(ones(M - 1, M - 1))) # could be p.chol_Σβ'
    needsrmul && rmul!(grad_b, p.chol_Σβ')
    for (i, j) in enumerate(rβ)
        gradient[j] += grad_b[i]
    end
    # copyto!(@view(gradient[rβ]), vec(grad_b))

    grad_θ = reshape(@view(gradient[rθ]), N, Q)
    mul!(grad_θ, helper_result, α, true, true)

    # not 100% sure if this is needed, we can also do this column by column with a loop or so.
    temp_grad_α = view(helper_grad_K_maxMQ, :, 1:Q)
    mul!(temp_grad_α, helper_result', θ)
    c1, c2 = first(rα_diag), first(rα_offdiag)
    for q in 1:Q
        for k in 1:K
            if q == k
                # multiply with α[k, q] because of the chain rule, originally α is exp transformed.
                gradient[c1] += temp_grad_α[k, q] * (needsα_mul * α[k, q] + !needsα_mul)
                c1 += 1
            elseif k > q
                # @show k, q, gradient[c2]
                gradient[c2] += temp_grad_α[k, q]
                c2 += 1
            end
        end
    end

    return loglik
end

function grad_log_lik_manual_vect_new!(gradient, p::LogTargetDensityMGPCMManGrad, α, θ, b, needsrmul::Bool=true, needsα_mul::Bool=true,
    assign_to_gradient::Bool=false)

    X = p.X
    rβ = p.rβ
    rθ = p.rθ
    rα_offdiag = p.rα_offdiag
    rα_diag = p.rα_diag
    # TODO: these allocations can be omitted
    grad_b_local = p.helper_grad_M
    grad_b_local2 = p.helper_grad_M2
    helper_result = p.helper_grad_NK
    helper_grad_K_maxMQ = p.helper_grad_K_maxMQ
    category_counts = p.category_counts
    A = p.A
    # TODO: why aren't these vectors?
    B = p.B
    C = p.C

    N = p.N
    K = p.K
    M = p.M
    Q = p.Q

    grad_b = view(helper_grad_K_maxMQ, :, 1:M-1)
    if assign_to_gradient
        grad_b .= .-category_counts
    else
        fill!(grad_b, zero(eltype(helper_grad_K_maxMQ)))
        grad_b .-= category_counts
    end

    loglik = zero(eltype(gradient))


    A_mul_B!(helper_result, θ, α')

    @inbounds for k in 1:K

        # A_mul_B!(B, θ, view(α, k, :))

        # TODO: shouldn't this be -b[k, 1] b[k, 1] is zero so it doesn't matter at the moment but in general it would
        fill!(view(A, :, 1), b[k, 1])
        LoopVectorization.@tturbo for m in 2:M, n in 1:N
            A[n, m] = (m - 1) * helper_result[n, k] - b[k, m]
        end
        # TODO: this loop can be optimized, the multiplication with can be done as repeated addition
        # LoopVectorization.@tturbo for n in 1:N, m in 2:M
        #     A[n, m] = (m - 1) * helper_result[n, k] - b[k, m]
        # end
        # A[n, m + 1] = A[n, m] + helper_result[n, k] + b[k, m] - b[k, m + 1]
        # TODO: b[k, m - 1] - b[k, m] == β[k, m - 1]!!!
        # LoopVectorization.@turbo for n in 1:N
        #     for m in 2:M
        #         m1 = m - 1
        #         A[n, m] = A[n, m1] + b[k, m1] + helper_result[n, k] - b[k, m]
        #     end
        # end

        # log_num_sum = sum(A[n, X[n, k] + 1] for n in axes(A, 1))
        # log_num_sum = LoopVectorization.vmapreduce((An, Xnk) -> An[Xnk + 1], +, eachrow(A), view(X, :, k))
        # NOTE: this appears to be faster than sum(<generator>) but only when N ~ 50_000
        # the speedup comes from the threading of the loop
        log_num_sum = zero(eltype(A))
        LoopVectorization.@tturbo for n in LoopVectorization.indices(A, 1)
            log_num_sum += A[n, X[n, k]+1]
        end

        custom_maximum_lv!(C, A)
        # sumC = LoopVectorization.vsum(C)
        sumC = VectorizedReduction.vtsum(C)

        fill!(B, zero(eltype(B)))
        # sumB = zero(eltype(B))
        LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
            val = exp(A[n, m] - C[n])
            A[n, m] = val
            B[n] += val
            # sumB += log(val)
        end
        # sumB = LoopVectorization.vsum(log, B)
        sumB = VectorizedReduction.vtsum(log, B)

        loglik += log_num_sum - sumC - sumB

        # LoopVectorization.@tturbo for n in 1:N
        #     Asum = zero(eltype(A))
        #     for m in 1:M-1
        #         Asum += m * A[n, m+1]
        #         grad_b[k, m] += A[n, m+1] / B[n]
        #     end
        #     helper_result[n, k] = X[n, k] - Asum / B[n]
        # end



        #=      Possible optimization of the loop below that failed

                A_mul_B_B_eq_0toMsub1!(C, A)
                # the above is a custom version of A_mul_B! with B equal to 0:M-1, e.g.,
                # A_mul_B!(C, A, collect(0:M-1))
                # test:
                # C2 = similar(C)
                # A_mul_B_B_eq_0toMsub1!(C2, A)
                # @assert C2 ≈ C

                LoopVectorization.@tturbo for n in 1:N
                    B[n] = one(eltype(B)) / B[n]
                end

                LoopVectorization.@tturbo for n in 1:N
                    helper_result[n, k] = X[n, k] - C[n] * B[n]
                end


                At_mul_B_col_indices_A_eq_2toM(grad_b_local2, A, B)
                # mul!(grad_b_local2, view(A, :, 2:M)', vec(B))
                # test
                # grad_b_local3 = similar(grad_b_local2)
                # At_mul_B_col_indices_A_eq_2toM(grad_b_local3, A, vec(B))
                # @assert grad_b_local2 ≈ grad_b_local3

                LoopVectorization.@turbo for m in 1:M-1
                    grad_b[k, m] += grad_b_local2[m]
                end
        =#
        #

        # grad_b_local = zeros(eltype(A), M-1)
        # TODO: this loop is more expensive than it should be
        # it doesn't contain exp yet is equally expensive as the one above...
        # it might also make sense to check if ew can merge this loop into the one above
        fill!(grad_b_local, zero(eltype(grad_b_local)))
        LoopVectorization.@tturbo for n in 1:N
            invB = 1 / B[n]
            # invB = B[n]
            Asum = zero(eltype(A))
            for m in 1:M-1
                Am = A[n, m+1]
                Asum += m * Am
                grad_b_local[m] += Am * invB
            end
            helper_result[n, k] = X[n, k] - Asum * invB
        end

        LoopVectorization.@turbo for m in 1:M-1
            grad_b[k, m] += grad_b_local[m]
        end
        #

    end
    # account for transformation (chain rule), can also be done without allocations
    # needsrmul && rmul!(grad_b, UnitLowerTriangular(ones(M - 1, M - 1))) # could be p.chol_Σβ'
    needsrmul && rmul!(grad_b, p.chol_Σβ')
    if assign_to_gradient
        for (i, j) in enumerate(rβ)
            gradient[j] = grad_b[i]
        end
    else
        for (i, j) in enumerate(rβ)
            gradient[j] += grad_b[i]
        end
    end
    # copyto!(@view(gradient[rβ]), vec(grad_b))

    grad_θ = reshape(@view(gradient[rθ]), N, Q)
    mul!(grad_θ, helper_result, α, true, !assign_to_gradient)

    # not 100% sure if this is needed, we can also do this column by column with a loop or so.
    temp_grad_α = view(helper_grad_K_maxMQ, :, 1:Q)
    # mul!(temp_grad_α, helper_result', θ)
    A_mul_B!(temp_grad_α, helper_result', θ)
    c1, c2 = first(rα_diag), first(rα_offdiag)
    if assign_to_gradient
        for q in 1:Q
            for k in 1:K
                if q == k
                    # multiply with α[k, q] because of the chain rule, originally α is exp transformed.
                    gradient[c1] = temp_grad_α[k, q] * (needsα_mul * α[k, q] + !needsα_mul)
                    c1 += 1
                elseif k > q
                    # @show k, q, gradient[c2]
                    gradient[c2] = temp_grad_α[k, q]
                    c2 += 1
                end
            end
        end
    else
        for q in 1:Q
            for k in 1:K
                if q == k
                    # multiply with α[k, q] because of the chain rule, originally α is exp transformed.
                    gradient[c1] += temp_grad_α[k, q] * (needsα_mul * α[k, q] + !needsα_mul)
                    c1 += 1
                elseif k > q
                    # @show k, q, gradient[c2]
                    gradient[c2] += temp_grad_α[k, q]
                    c2 += 1
                end
            end
        end
    end

    return loglik
end

#=
N, K, M, Q = 25_000, 30, 5, 3
X, parameters = simulate_gpcm(N, K, M, Q)
p0 = LogTargetDensityMGPCMManGrad(X, M, Q)
p = p0
α, θ, b = parameters.α, parameters.θ, parameters.b
gradient = p.gradient
randn!(p.A);randn!(p.B)
p1 = LogTargetDensityMGPCMManGrad(X, M, Q)
fill!(p0.gradient, zero(eltype(p0.gradient)))
fill!(p1.gradient, zero(eltype(p1.gradient)))
logp0 = grad_log_lik_manual_vect!(p0.gradient, p0, parameters.α, parameters.θ, parameters.b, false, false)
logp1 = grad_log_lik_manual_vect_new!(p1.gradient, p1, parameters.α, parameters.θ, parameters.b, false, false, true)
@assert logp0 ≈ logp1
@assert p0.gradient ≈ p1.gradient
f0(p, parameters) = grad_log_lik_manual_vect!(    p.gradient, p, parameters.α, parameters.θ, parameters.b, false, false)
f1(p, parameters) = grad_log_lik_manual_vect_new!(p.gradient, p, parameters.α, parameters.θ, parameters.b, false, false, true)

b0 = @benchmark f0($p0, $parameters)
b1 = @benchmark f1($p1, $parameters)
display.((b0, b1))
judge(median(b1), median(b0))

@profview_allocs for _ in 1:100; f1(p1, parameters); end;
@profview for _ in 1:100; f1(p1, parameters); end;
=#

struct LogTargetDensityMGPCMManGrad_no_α{T<:LogTargetDensityMGPCMManGrad}
    ℓπ_with_α::T
    θ::Vector{Float64}
    α_offdiag::Vector{Float64}
    r1::UnitRange
    r2::UnitRange
    r3from::UnitRange
    r3to::UnitRange
    r13::Vector{Int}
end

function LogTargetDensityMGPCMManGrad_no_α(X::Matrix{Int}, M::Int, Q::Int)
    ℓπ_with_α = LogTargetDensityMGPCMManGrad(X, M, Q)
    θ = similar(ℓπ_with_α.gradient)
    α_offdiag = similar(ℓπ_with_α.gradient, length(ℓπ_with_α.rα_offdiag))

    r1 = 1:last(ℓπ_with_α.rθ)
    r2 = last(r1) .+ eachindex(ℓπ_with_α.rα_offdiag)
    r3from = last(r1)+1:length(ℓπ_with_α.gradient)-length(ℓπ_with_α.rα_offdiag)
    r3to = last(r2) .+ eachindex(r3from)
    r13 = [r1; r3to]

    return LogTargetDensityMGPCMManGrad_no_α(ℓπ_with_α, θ, α_offdiag, r1, r2, r3from, r3to, r13)
end
LogDensityProblems.dimension(p::LogTargetDensityMGPCMManGrad_no_α) = length(p.ℓπ_with_α.gradient) - length(p.α_offdiag)

function LogDensityProblems.logdensity(p::LogTargetDensityMGPCMManGrad_no_α, θall, what::Symbol=:both)
    set_θ!(p, θall)
    return LogDensityProblems.logdensity(p.ℓπ_with_α, p.θ, what)
end

function set_θ!(p::LogTargetDensityMGPCMManGrad_no_α, θall)
    θ = p.θ
    copyto!(@view(θ[p.r1]), @view(θall[p.r1]))
    copyto!(@view(θ[p.r2]), p.α_offdiag)
    copyto!(@view(θ[p.r3to]), @view(θall[p.r3from]))
end

function LogDensityProblems.logdensity_and_gradient(p::LogTargetDensityMGPCMManGrad_no_α, θall, what::Symbol=:both)

    # θ = p.θ

    # r1 = 1:last(p.ℓπ_with_α.rθ)
    # copyto!(@view(θ[p.r1]), @view(θall[p.r1]))

    # r2 = last(r1) .+ eachindex(p.α_offdiag)
    # copyto!(@view(θ[p.r2]), p.α_offdiag)

    # r3from = last(r1) + 1 : length(θall)
    # r3to   = last(r2) .+ length(r3from)
    # copyto!(@view(θ[p.r3to]), @view(θall[p.r3from]))

    # c = last(p.ℓπ_with_α.rθ) + 1
    # for i in eachindex(p.α_offdiag)
    #     θ[c] = p.α_offdiag[i]
    #     c += 1
    # end
    # for i in last(p.ℓπ_with_α.rθ) + 1:length(θall)
    #     θ[c] = θall[i]
    #     c += 1
    # end

    set_θ!(p, θall)
    logdens, gradient = LogDensityProblems.logdensity_and_gradient(p.ℓπ_with_α, p.θ, what)
    return logdens, gradient[p.r13]#view(gradient, r13)
end

function LogDensityProblems.capabilities(::Type{LogTargetDensityMGPCMManGrad_no_α{T}}) where T
    return LogDensityProblems.LogDensityOrder{1}()
end



function get_new_names(ℓπ)
    K = ℓπ.K
    M = ℓπ.M
    N = ℓπ.N
    Q = ℓπ.Q
    βnms = [Symbol("β[$i, $j]") for i in 1:K, j in 1:M-1]
    θnms = [Symbol("θ[$i, $j]") for i in 1:N, j in 1:Q]
    α_offdiag_nms = [Symbol("α_offdiag[$i]") for i in 1:ℓπ.E_offdiag]
    α_diag_nms = [Symbol("α_diag[$i]") for i in 1:Q]
    return [vec(βnms); vec(θnms); vec(α_offdiag_nms); vec(α_diag_nms)]
end

function get_new_names(ℓπ::LogTargetDensityMGPCMManGrad_no_α)
    K = ℓπ.ℓπ_with_α.K
    M = ℓπ.ℓπ_with_α.M
    N = ℓπ.ℓπ_with_α.N
    Q = ℓπ.ℓπ_with_α.Q
    E_offdiag = ℓπ.ℓπ_with_α.E_offdiag
    βnms = [Symbol("β[$i, $j]") for i in 1:K, j in 1:M-1]
    θnms = [Symbol("θ[$i, $j]") for i in 1:N, j in 1:Q]
    α_offdiag_nms = [Symbol("α_offdiag[$i]") for i in 1:E_offdiag]
    α_diag_nms = [Symbol("α_diag[$i]") for i in 1:Q]
    γ_nms = [Symbol("γ[$i]") for i in 1:E_offdiag]
    return [vec(βnms); vec(θnms); vec(α_offdiag_nms); vec(α_diag_nms); vec(γ_nms)]
end


# unclear if I shouldn't just pass model directly?
get_ahmc_model(ℓπ::LogTargetDensityMGPCM) = AdvancedHMC.LogDensityModel(LogDensityProblemsAD.ADgradient(AutoMooncake(; config=nothing), ℓπ))
get_ahmc_model(ℓπ::LogTargetDensityMGPCMManGrad) = AdvancedHMC.LogDensityModel(ℓπ)
get_ahmc_model(ℓπ::LogTargetDensityMGPCMManGrad_no_α) = AdvancedHMC.LogDensityModel(ℓπ)
function run_ahmc(ℓπ::T, δ, initial_θ; n_samples::Int=2000, n_adapts::Int=1000) where {T<:Union{LogTargetDensityMGPCM,LogTargetDensityMGPCMManGrad}}

    model = get_ahmc_model(ℓπ)
    # δ = 0.65
    metric = AdvancedHMC.DiagEuclideanMetric(ℓπ.dim)
    hamiltonian = AdvancedHMC.Hamiltonian(metric, model)
    initial_ϵ = AdvancedHMC.find_good_stepsize(hamiltonian, initial_θ)
    integrator = AdvancedHMC.Leapfrog(initial_ϵ)
    kernel = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(integrator, AdvancedHMC.GeneralisedNoUTurn()))
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(δ, integrator))
    nuts2 = AdvancedHMC.HMCSampler(kernel, metric, adaptor)
    rng = Random.default_rng()

    t0 = time()
    samples = AbstractMCMC.mcmcsample(rng, model, nuts2, n_adapts + n_samples; n_adapts=n_adapts, initial_params=initial_θ, progress=true, chain_type=Chains)
    t1 = time()
    # stats = AbstractMCMC.SamplingStats(t0, t1, t1 - t0)

    oldnames = samples.name_map.parameters::Vector{Symbol}
    newnames = get_new_names(ℓπ)

    samples2 = MCMCChains.replacenames(samples, Dict(oldnames .=> newnames))
    samples3 = MCMCChains.setinfo(samples2, (start_time=t0, stop_time=t1))
    samples3.value.data === samples.value.data # no copying!
    samples3.value.data[:, ℓπ.rα_diag, :] .= exp.(samples3.value.data[:, ℓπ.rα_diag, :])

    return samples3
end

function run_ahmc2(ℓπ::T, δ, initial_θ; n_samples::Int=2000, n_adapts::Int=1000) where {T<:Union{LogTargetDensityMGPCM,LogTargetDensityMGPCMManGrad}}

    model = get_ahmc_model(ℓπ)
    # δ = 0.65
    metric = AdvancedHMC.DiagEuclideanMetric(ℓπ.dim)
    hamiltonian = AdvancedHMC.Hamiltonian(metric, model)
    initial_ϵ = AdvancedHMC.find_good_stepsize(hamiltonian, initial_θ)
    integrator = AdvancedHMC.Leapfrog(initial_ϵ)
    kernel = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(integrator, AdvancedHMC.GeneralisedNoUTurn()))
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(δ, integrator))

    # nuts2 = AdvancedHMC.HMCSampler(kernel, metric, adaptor)
    rng = Random.default_rng()

    # θs, stats = AdvancedHMC.sample(rng, hamiltonian, kernel, initial_θ, 3, adaptor, 3; drop_warmup = true, progress = true)

    t02 = time()
    θs::Vector{Vector{Float64}}, stats = AdvancedHMC.sample(rng, hamiltonian, kernel, initial_θ, n_adapts + n_samples, adaptor, n_adapts; drop_warmup=true, progress=true)
    t12 = time()
    θsm = stack(θs, dims=1)

    newnames = get_new_names(ℓπ)

    chn = MCMCChains.Chains(θsm, newnames, info=(start_time=t02, stop_time=t12))
    chn.value.data[:, ℓπ.rα_diag, :] .= exp.(chn.value.data[:, ℓπ.rα_diag, :])

    return chn
end

function run_ahmc3(ℓπ::T, δ, initial_θ; n_samples::Int=2000, n_adapts::Int=1000) where {T<:Union{LogTargetDensityMGPCM,LogTargetDensityMGPCMManGrad}}

    model = get_ahmc_model(ℓπ)
    # δ = 0.65
    metric = AdvancedHMC.DiagEuclideanMetric(ℓπ.dim)
    hamiltonian = AdvancedHMC.Hamiltonian(metric, model)
    initial_ϵ = AdvancedHMC.find_good_stepsize(hamiltonian, initial_θ)
    integrator = AdvancedHMC.Leapfrog(initial_ϵ)
    kernel = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(integrator, AdvancedHMC.GeneralisedNoUTurn()))
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(δ, integrator))

    rng = Random.default_rng()
    progress = true
    drop_warmup = true
    verbose = true
    TT = Vector{Float64}

    h, κ = hamiltonian, kernel
    θ = initial_θ

    n_samples = n_samples + n_adapts

    t02 = time()
    # TODO: write a custom sample loop here!
    # Probably just copy the definitions of sample in advancedhmc.jl
    n_keep = n_samples - (drop_warmup ? n_adapts : 0)
    θs, stats = Vector{TT}(undef, n_keep), Vector{NamedTuple}(undef, n_keep)
    num_divergent_transitions = 0
    num_divergent_transitions_during_adaption = 0
    # Initial sampling
    h, t = AdvancedHMC.sample_init(rng, h, θ)
    # Progress meter
    pm = progress ? ProgressMeter.Progress(n_samples; desc="Sampling", barlen=31) : nothing
    timee = @elapsed for i in 1:n_samples
        # Make a transition
        t = AdvancedHMC.transition(rng, h, κ, t.z)
        # Adapt h and κ; what mutable is the adaptor
        tstat = AdvancedHMC.stat(t)
        h, κ, isadapted = AdvancedHMC.adapt!(h, κ, adaptor, i, n_adapts, t.z.θ, tstat.acceptance_rate)
        if isadapted
            num_divergent_transitions_during_adaption += tstat.numerical_error
        else
            num_divergent_transitions += tstat.numerical_error
        end
        tstat = merge(tstat, (is_adapt=isadapted,))
        # Update progress meter
        if pm !== nothing
            percentage_divergent_transitions =
                num_divergent_transitions / max(i - n_adapts, 1)
            percentage_divergent_transitions_during_adaption =
                num_divergent_transitions_during_adaption / min(i, n_adapts)
            if percentage_divergent_transitions > 0.25
                @warn "The level of numerical errors is high. Please check the model carefully." maxlog = 3
            end
            # Do include current iteration and mass matrix
            AdvancedHMC.pm_next!(
                pm,
                (
                    iterations=i,
                    ratio_divergent_transitions=round(
                        percentage_divergent_transitions; digits=2
                    ),
                    ratio_divergent_transitions_during_adaption=round(
                        percentage_divergent_transitions_during_adaption; digits=2
                    ),
                    tstat...,
                    mass_matrix=h.metric,
                ),
            )
            # Report finish of adapation
        elseif verbose && isadapted && i == n_adapts
            @info "Finished $n_adapts adapation steps" adaptor κ.τ.integrator h.metric
        end
        # Store sample
        if !drop_warmup || i > n_adapts
            j = i - drop_warmup * n_adapts
            θs[j], stats[j] = t.z.θ, tstat
        end
    end
    # Report end of sampling
    if verbose
        EBFMI_est = AdvancedHMC.EBFMI(map(s -> s.hamiltonian_energy, stats))
        average_acceptance_rate = mean(map(s -> s.acceptance_rate, stats))
        if θ isa AbstractVector
            n_chains = 1
        else
            n_chains = size(θ, 2)
            # Make sure that arrays are on CPU before printing.
            EBFMI_est = convert(Vector{eltype(EBFMI_est)}, EBFMI_est)
            average_acceptance_rate = convert(
                Vector{eltype(average_acceptance_rate)}, average_acceptance_rate
            )
            EBFMI_est = "[" * join(EBFMI_est, ", ") * "]"
            average_acceptance_rate = "[" * join(average_acceptance_rate, ", ") * "]"
        end
        @info "Finished $n_samples sampling steps for $n_chains chains in $timee (s)" h κ EBFMI_est average_acceptance_rate
    end
    # return θs, stats

    # θs::Vector{Vector{Float64}}, stats = AdvancedHMC.sample(rng, hamiltonian, kernel, initial_θ, n_adapts + n_samples, adaptor, n_adapts; drop_warmup = true, progress = true)
    t12 = time()
    θsm = stack(θs, dims=1)

    newnames = get_new_names(ℓπ)

    chn = MCMCChains.Chains(θsm, newnames, info=(start_time=t02, stop_time=t12))
    chn.value.data[:, ℓπ.rα_diag, :] .= exp.(chn.value.data[:, ℓπ.rα_diag, :])

    return chn
end

function run_ahmc4_with_moms(ℓπ::T, δ, initial_θ, spl_moms::MOMS; n_samples::Int=2000, n_adapts::Int=1000) where {T<:LogTargetDensityMGPCMManGrad_no_α}

    model = get_ahmc_model(ℓπ)
    # δ = 0.65
    metric = AdvancedHMC.DiagEuclideanMetric(LogDensityProblems.dimension(ℓπ))
    hamiltonian = AdvancedHMC.Hamiltonian(metric, model)
    initial_ϵ = AdvancedHMC.find_good_stepsize(hamiltonian, initial_θ)
    integrator = AdvancedHMC.Leapfrog(initial_ϵ)
    kernel = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(integrator, AdvancedHMC.GeneralisedNoUTurn()))
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(δ, integrator))

    rng = Random.default_rng()
    progress = true
    drop_warmup = true
    verbose = true
    TT = Vector{Float64}

    h, κ = hamiltonian, kernel
    θ = initial_θ

    ldf = γθ -> begin
        for i in eachindex(ℓπ.α_offdiag)
            ℓπ.α_offdiag[i] = γθ[i] * γθ[i+length(ℓπ.α_offdiag)]
        end
        LogDensityProblems.logdensity(ℓπ, ℓπ.θ)
    end

    n_samples = n_samples + n_adapts

    current_θ = ℓπ.α_offdiag
    current_γ = .!iszero.(current_θ)

    t02 = time()
    # TODO: write a custom sample loop here!
    # Probably just copy the definitions of sample in advancedhmc.jl
    n_keep = n_samples - (drop_warmup ? n_adapts : 0)
    θs, stats = Vector{TT}(undef, n_keep), Vector{NamedTuple}(undef, n_keep)
    γs = Vector{TT}(undef, n_keep)
    θs2 = Vector{TT}(undef, n_keep)
    num_divergent_transitions = 0
    num_divergent_transitions_during_adaption = 0
    # Initial sampling
    h, t = AdvancedHMC.sample_init(rng, h, θ)
    # Progress meter
    pm = progress ? ProgressMeter.Progress(n_samples; desc="Sampling", barlen=31) : nothing
    timee = @elapsed for i in 1:n_samples
        # Make a transition
        t = AdvancedHMC.transition(rng, h, κ, t.z)
        # Adapt h and κ; what mutable is the adaptor
        tstat = AdvancedHMC.stat(t)
        h, κ, isadapted = AdvancedHMC.adapt!(h, κ, adaptor, i, n_adapts, t.z.θ, tstat.acceptance_rate)
        if isadapted
            num_divergent_transitions_during_adaption += tstat.numerical_error
        else
            num_divergent_transitions += tstat.numerical_error
        end
        tstat = merge(tstat, (is_adapt=isadapted,))

        # modified part: MOMS step
        # need to ensure that ℓπ.θ equals the current θ!
        set_θ!(ℓπ, t.z.θ)
        current_log_p = t.stat.log_density
        current_log_p ≈ LogDensityProblems.logdensity(ℓπ, t.z.θ)
        # LogDensityProblems.logdensity(ℓπ, ℓπ.θ) # TODO: why isn't this identical to the one above?
        between_accepted, within_accepted = _moms_proposal_workhorse!!(rng, current_γ, current_θ, spl_moms, current_log_p, ldf)



        # Update progress meter
        if pm !== nothing
            percentage_divergent_transitions =
                num_divergent_transitions / max(i - n_adapts, 1)
            percentage_divergent_transitions_during_adaption =
                num_divergent_transitions_during_adaption / min(i, n_adapts)
            if percentage_divergent_transitions > 0.25
                @warn "The level of numerical errors is high. Please check the model carefully." maxlog = 3
            end
            # Do include current iteration and mass matrix
            AdvancedHMC.pm_next!(
                pm,
                (
                    iterations=i,
                    ratio_divergent_transitions=round(percentage_divergent_transitions; digits=2),
                    ratio_divergent_transitions_during_adaption=round(percentage_divergent_transitions_during_adaption; digits=2),
                    tstat...,
                    mass_matrix=h.metric,
                    current_γ_included=sum(current_γ),
                    between_accepted=between_accepted,
                    within_accepted=within_accepted,
                ),
            )
            # Report finish of adapation
        elseif verbose && isadapted && i == n_adapts
            @info "Finished $n_adapts adapation steps" adaptor κ.τ.integrator h.metric
        end
        # Store sample
        if !drop_warmup || i > n_adapts
            j = i - drop_warmup * n_adapts
            θs[j], stats[j] = t.z.θ, tstat
            γs[j] = copy(current_γ)
            θs2[j] = copy(current_θ)
        end
    end
    # Report end of sampling
    if verbose
        EBFMI_est = AdvancedHMC.EBFMI(map(s -> s.hamiltonian_energy, stats))
        average_acceptance_rate = mean(map(s -> s.acceptance_rate, stats))
        if θ isa AbstractVector
            n_chains = 1
        else
            n_chains = size(θ, 2)
            # Make sure that arrays are on CPU before printing.
            EBFMI_est = convert(Vector{eltype(EBFMI_est)}, EBFMI_est)
            average_acceptance_rate = convert(
                Vector{eltype(average_acceptance_rate)}, average_acceptance_rate
            )
            EBFMI_est = "[" * join(EBFMI_est, ", ") * "]"
            average_acceptance_rate = "[" * join(average_acceptance_rate, ", ") * "]"
        end
        @info "Finished $n_samples sampling steps for $n_chains chains in $timee (s)" h κ EBFMI_est average_acceptance_rate
    end
    # return θs, stats

    # θs::Vector{Vector{Float64}}, stats = AdvancedHMC.sample(rng, hamiltonian, kernel, initial_θ, n_adapts + n_samples, adaptor, n_adapts; drop_warmup = true, progress = true)
    t12 = time()
    θsm = hcat(stack(θs, dims=1), stack(θs2, dims=1), stack(γs, dims=1))

    newnames = get_new_names(ℓπ)

    chn = MCMCChains.Chains(θsm, newnames, info=(start_time=t02, stop_time=t12))
    chn.value.data[:, ℓπ.ℓπ_with_α.rα_diag, :] .= exp.(chn.value.data[:, ℓπ.ℓπ_with_α.rα_diag, :])

    return chn
end


# identical to loglik_new4

function loglik_new4_with_rrule(α, θ, b, ℓπ::U) where {U<:LogTargetDensityMGPCMManGrad}

    # best single threaded one, few allocations
    # manual version of helper that works nicer with AD
    # @show α#, θ, b
    X = ℓπ.X
    N, K = size(X)
    M = size(b, 2) # isn't this wrong!?!? at least it is in general?
    # @show M
    Q = size(α, 2)

    T = promote_type(eltype(α), eltype(θ), eltype(b))
    result = zero(T)
    helper_mem = Vector{T}(undef, M)
    # could be in long format?
    # @inbounds for n in 1:N, k in 1:K
    @inbounds for k in 1:K, n in 1:N
        # dotprod = dot(view(α, k, :), view(θ, n, :))
        dotprod = zero(eltype(α))
        for m in 1:Q
            dotprod += α[k, m] * θ[n, m]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        # log_den = helper(k, dotprod, b, M)#LogExpFunctions.logsumexp(m * dotprod - b[k, m] for m in 1:M)
        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
        # (k == 1 || k == 10) && n == 1 && @show n, k, logprob, log_num, log_den, helper_mem
    end
    # @show result
    return result
end

# function loglik_new4_with_rrule(α, θ, b, ℓπ::U) where {U<:LogTargetDensityMGPCMManGrad}
#
#     # fastest one but not AD compatible
#     # should probably uncomment the one above as well and use dispatch to pick the right one
#     X                     = ℓπ.X
#     # TODO: these allocations can be omitted
#     helper_result         = ℓπ.helper_grad_NK
#     A                     = ℓπ.A
#     # TODO: why aren't these vectors?
#     B                     = ℓπ.B
#     C                     = ℓπ.C
#
#     N                     = ℓπ.N
#     K                     = ℓπ.K
#     M                     = ℓπ.M
#
#     loglik = zero(eltype(α))
#
#     A_mul_B!(helper_result, θ, α')
#
#     @inbounds for k in 1:K
#
#         fill!(view(A, :, 1), -b[k, 1])
#         LoopVectorization.@tturbo for m in 2:M, n in 1:N
#             A[n, m] = (m - 1) * helper_result[n, k] - b[k, m]
#         end
#
#         log_num_sum = zero(eltype(A))
#         LoopVectorization.@tturbo for n in LoopVectorization.indices(A, 1)
#             log_num_sum += A[n, X[n, k] + 1]
#         end
#
#         custom_maximum_lv!(C, A)
#         sumC = VectorizedReduction.vtsum(C)
#
#         # unclear if this can't be done faster
#         fill!(B, zero(eltype(B)))
#         LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
#             val = exp(A[n, m] - C[n])
#             B[n] += val
#         end
#         sumB = VectorizedReduction.vtsum(log, B)
#
#         loglik += log_num_sum - sumC - sumB
#
#     end
#
#     return loglik
# end

# N, K, M, Q = 25000, 10, 5, 3
# X, parameters = simulate_gpcm(N, K, M, Q)
# p = LogTargetDensityMGPCMManGrad(X, M, Q)
# e0 = loglik_new4_with_rrule(    parameters.α, parameters.θ, parameters.b, p)
# e1 = loglik_new4_with_rrule_new(parameters.α, parameters.θ, parameters.b, p)
# @assert e0 ≈ e1
# b0 = @benchmark loglik_new4_with_rrule(    $parameters.α, $parameters.θ, $parameters.b, $p)
# b1 = @benchmark loglik_new4_with_rrule_new($parameters.α, $parameters.θ, $parameters.b, $p)
# display.((b0, b1))
# judge(median(b1), median(b0))

# function ChainRulesCore.rrule(::typeof(loglik_new4_with_rrule), α, θ, b, p::T) where {T<:LogTargetDensityMGPCMManGrad}
#     # @show α, θ, b
#     # throw(error("test"))
#     # gradient = copy(p.gradient)
#     # fill!(gradient, zero(eltype(gradient)))
#     # logp = grad_log_lik_manual_vect!(gradient, p, α, θ, b, false, false)
#     gradient = p.gradient
#     logp = grad_log_lik_manual_vect_new!(gradient, p, α, θ, b, false, false, true)

#     function pullback(Δ)

#         gradient .*= Δ
#         dα_diag = @view(gradient[p.rα_diag])
#         dα_offdiag = @view(gradient[p.rα_offdiag])
#         dα = p.α
#         Λ_from_diag_and_offdiag!(dα, dα_diag, dα_offdiag)
#         # dα = Λ_from_diag_and_offdiag(dα_diag, dα_offdiag)

#         # dθ = reshape(@view(gradient[p.rθ]), p.N, p.Q)
#         dθ = reshape(gradient[p.rθ], p.N, p.Q)
#         db = hcat(zeros(p.K), reshape(@view(gradient[p.rβ]), p.K, p.M - 1))

#         return (ChainRulesCore.NoTangent(), dα, dθ, db, ChainRulesCore.NoTangent())
#     end

#     return logp, pullback
# end

# Mooncake.@from_chainrules Mooncake.DefaultCtx Tuple{typeof(loglik_new4_with_rrule), AbstractMatrix{Float64}, AbstractMatrix{Float64}, AbstractMatrix{Float64}, LogTargetDensityMGPCMManGrad} true ReverseMode
# Mooncake.@from_chainrules Mooncake.DefaultCtx Tuple{typeof(loglik_new4_with_rrule), Matrix{Float64}, Matrix{Float64}, Matrix{Float64}, LogTargetDensityMGPCMManGrad} true ReverseMode
# Mooncake.rrule!!(Mooncake.zero_fcodual(custom_likelihood), Mooncake.zero_fcodual(a), Mooncake.zero_fcodual(b), Mooncake.zero_fcodual(c), Mooncake.zero_fcodual(workspace))

# Custom Mooncake rrule - do NOT call grad_log_lik_manual_vect_new! which uses LoopVectorization
function Mooncake.rrule!!(::Mooncake.DefaultCtx, f::typeof(loglik_new4_with_rrule), α, θ, b, p::LogTargetDensityMGPCMManGrad)
    # Compute function value and gradient using the optimized version
    gradient = similar(p.gradient)
    fill!(gradient, zero(eltype(gradient)))
    logp = grad_log_lik_manual_vect_new!(gradient, p, α, θ, b, false, false, true)

    # Return primal with a closure that computes pullback on demand
    function pullback!!(Δ::Real, buffer::Mooncake.RData)
        # Create working copies for gradient computation
        grad_copy = copy(gradient)
        grad_copy .*= Δ

        # Extract tangents for parameters
        dα_diag = @view(grad_copy[p.rα_diag])
        dα_offdiag = @view(grad_copy[p.rα_offdiag])
        dα = zero(α)
        Λ_from_diag_and_offdiag!(dα, dα_diag, dα_offdiag)

        dθ = reshape(@view(grad_copy[p.rθ]), size(θ))
        db = hcat(zeros(p.K), reshape(@view(grad_copy[p.rβ]), p.K, p.M - 1))

        return (Mooncake.NoRData(), dα, dθ, db, Mooncake.NoRData())
    end

    return Mooncake.fcodual(logp, pullback!!)
end

function i_to_k(i, Q, K)
    c = 1
    for q in 1:Q, k in q+1:K
        c == i && return k
        c += 1
    end
end

function make_custom_logjoint(model, vi)

    # if DynamicPPL.islinked(vi)
    #     DynamicPPL.invlink!!(vi, model)
    # end

    θ = vi[DynamicPPL.@varname(θ)]
    β = vi[DynamicPPL.@varname(β)]
    α_diag = vi[DynamicPPL.@varname(α_diag)]
    ℓπ = model.args.ℓπ
    b = β2b!(ℓπ.b, β)
    α = ℓπ.α
    Q = ℓπ.Q
    K = ℓπ.K
    for q in 1:Q
        for k in 1:q-1
            α[k, q] = zero(eltype(α))
        end
        α[q, q] = α_diag[q]
    end

    # ℓπ.
    πγ = filldist(Bernoulli(0.5), ℓπ.E_offdiag)
    X = ℓπ.X

    return function (αγ, i)
        c = 1
        offset = length(αγ) ÷ 2
        γ = @view(αγ[1:offset])
        α_offdiag = @view(αγ[offset+1:end])
        for q in 1:Q, k in q+1:K
            α[k, q] = α_offdiag[c] * γ[c]
            c += 1
        end
        # @show α

        sᵧ = Int(sum(γ))
        πα_offdiag = SpikeAndSlabPrior(Int.(γ), MvNormal(FillArrays.Zeros(sᵧ), I))
        # @show α
        k = i_to_k(i, Q, K)

        return loglik_new4(X, α, θ, b, k) + logpdf(πα_offdiag, α_offdiag) + logpdf(πγ, γ)
    end
end


function loglik_new4_α(α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad)

    X = ℓπ.X
    M = size(b, 2)
    N, Q = size(θ)

    T = promote_type(eltype(α), eltype(θ), eltype(b))
    result = zero(T)
    helper_mem = Vector{T}(undef, M)

    for n in 1:N

        dotprod = zero(eltype(α))
        for q in 1:Q
            dotprod += α[q] * θ[n, q]
        end

        xₙₖ = X[n, k]
        log_num = xₙₖ * dotprod - b[k, xₙₖ+1]

        for m in 1:M
            helper_mem[m] = (m - 1) * dotprod - b[k, m]
        end
        max_helper = maximum(helper_mem)
        log_den = max_helper + log(sum(x -> exp(x - max_helper), helper_mem))

        logprob = log_num - log_den

        result += logprob
    end
    return result
end

# same as the above but not AD-compatible (should be done via dispatch)
function loglik_new4_α_noAD(αk, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad)

    X = ℓπ.X
    M = size(b, 2)
    N, Q = size(θ)

    A, B, C = ℓπ.A, ℓπ.B, ℓπ.C

    A_mul_B!(B, θ, αk)
    fill!(view(A, :, 1), b[k, 1])
    LoopVectorization.@tturbo for m in 2:M, n in 1:N
        A[n, m] = (m - 1) * B[n] - b[k, m]
    end

    log_num_sum = sum(A[n, X[n, k]+1] for n in axes(A, 1))
    # @fastmath maximum!(C, A)
    custom_maximum_lv!(C, A)
    sumC = LoopVectorization.vsum(C)

    fill!(B, zero(eltype(B)))
    LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
        A[n, m] = exp(A[n, m] - C[n])
        B[n] += A[n, m]
    end
    sumB = LoopVectorization.vsum(log, B)

    return log_num_sum - sumC - sumB

end

# N, K, M, Q = 5000, 20, 5, 2
# X, parameters = simulate_gpcm(N, K, M, Q)
# ℓπ = LogTargetDensityMGPCMManGrad(X, M, Q)
# k = 3
# αk = parameters.α[k, :]
# e0 = loglik_new4_α(αk, parameters.θ, parameters.b, k, ℓπ)
# e1 = loglik_new4_α_noAD(αk, parameters.θ, parameters.b, k, ℓπ)
# println("e0 ≈ e1: ", e0 ≈ e1)
# # @code_warntype loglik_new4_α_noAD(parameters.α, parameters.θ, parameters.b, k, ℓπ)
# b0 = @benchmark loglik_new4_α(     $αk, $parameters.θ, $parameters.b, $k, $ℓπ)
# b1 = @benchmark loglik_new4_α_noAD($αk, $parameters.θ, $parameters.b, $k, $ℓπ)
# display.((b0, b1))
# judge(median(b1), median(b0))


grad_loglik_new4_α(α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α)) = grad_loglik_new4_α!(similar(α), α, θ, b, k, ℓπ, active_α_idx)
function grad_loglik_new4_α!(gradient, α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α))

    M = size(b, 2)
    N = size(θ, 1)
    X = ℓπ.X

    A = ℓπ.A
    B = ℓπ.B
    C = ℓπ.C
    helper_result = view(ℓπ.helper_grad_NK, :, 1)

    A_mul_B!(B, θ, α)

    fill!(view(A, :, 1), b[k, 1])
    LoopVectorization.@tturbo for m in 2:M, n in 1:N
        # A[n, m] = (m - 1) * helper_result[n, k] - b[k, m]
        A[n, m] = (m - 1) * B[n] - b[k, m]
    end

    # log_num_sum = sum(A[n, X[n, k] + 1] for n in axes(A, 1))
    # @fastmath maximum!(C, A)
    custom_maximum_lv!(C, A)
    # sumC = LoopVectorization.vsum(C)


    fill!(B, zero(eltype(B)))
    LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
        A[n, m] = exp(A[n, m] - C[n])
        B[n] += A[n, m]
    end
    # sumB = LoopVectorization.vsum(log, B)

    # loglik += log_num_sum - sumC - sumB

    LoopVectorization.@tturbo for n in 1:N
        Asum = zero(eltype(A))
        for m in 1:M-1
            Asum += m * A[n, m+1]
            # grad_b[k, m] += A[n, m+1] / B[n]
        end
        helper_result[n] = X[n, k] - Asum / B[n]
    end

    mul!(gradient, view(θ, :, active_α_idx)', helper_result)
    return gradient
end

hessian_loglik_new4_α(α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α)) = hessian_loglik_new4_α!(similar(α, length(α), length(α)), α, θ, b, k, ℓπ, active_α_idx)
function hessian_loglik_new4_α!(hessian, α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α))

    M = size(b, 2)
    N, Q = size(θ)
    # X = ℓπ.X

    A = ℓπ.A
    B = ℓπ.B
    C = ℓπ.C
    Var_m = view(ℓπ.helper_grad_NK, :, 1)

    A_mul_B!(B, θ, α)

    fill!(view(A, :, 1), b[k, 1])
    LoopVectorization.@tturbo for m in 2:M, n in 1:N
        # A[n, m] = (m - 1) * helper_result[n, k] - b[k, m]
        A[n, m] = (m - 1) * B[n] - b[k, m]
    end

    # log_num_sum = sum(A[n, X[n, k] + 1] for n in axes(A, 1))
    # @fastmath maximum!(C, A)
    custom_maximum_lv!(C, A)
    # sumC = LoopVectorization.vsum(C)


    fill!(B, zero(eltype(B)))
    LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
        val = exp(A[n, m] - C[n])
        A[n, m] = val
        B[n] += val
    end
    # sumB = LoopVectorization.vsum(log, B)

    # loglik += log_num_sum - sumC - sumB

    LoopVectorization.@tturbo for n in 1:N
        invBV = 1 / B[n]
        Asum = zero(eltype(A))
        A²sum = zero(eltype(A))
        for m in 1:M-1
            Asum += m * A[n, m+1]
            A²sum += m * m * A[n, m+1]
            # grad_b[k, m] += A[n, m+1] / B[n]
        end
        𝔼ₙₖm = Asum * invBV
        𝔼ₙₖm² = A²sum * invBV
        Var_m[n] = 𝔼ₙₖm² - abs2(𝔼ₙₖm)
    end

    fill!(hessian, zero(eltype(hessian)))
    # LoopVectorization.@turbo
    for q1 in axes(hessian, 1)
        for q2 in q1:size(hessian, 2)
            qθ1 = active_α_idx[q1]
            qθ2 = active_α_idx[q2]
            # hessian[q1, q2] = zero(eltype(hessian))
            val = zero(eltype(hessian))
            for n in axes(θ, 1)
                val -= Var_m[n] * θ[n, qθ1] * θ[n, qθ2]
            end
            hessian[q1, q2] = val
            if q1 != q2
                hessian[q2, q1] = val
            end
        end
    end
    return hessian
end

function loglik_grad_hess(α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α))
    F = zero(eltype(α))
    G = similar(α)
    H = similar(α, length(α), length(α))
    return loglik_grad_hess!(F, G, H, α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx), G, H
end
#=
function loglik_grad_hess!(F, gradient, hessian, α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx = eachindex(α))

    M = size(b, 2)
    N = size(θ, 1)
    X = ℓπ.X

    A     = ℓπ.A
    B     = ℓπ.B
    C     = ℓπ.C

    helper_result = view(ℓπ.helper_grad_NK, :, 1)
    Var_m         = view(ℓπ.helper_grad_NK, :, 2)

    A_mul_B!(B, θ, α)

    fill!(view(A, :, 1), b[k, 1])
    LoopVectorization.@tturbo for m in 2:M, n in 1:N
        A[n, m] = (m - 1) * B[n] - b[k, m]
    end

    # @fastmath maximum!(C, A)
    custom_maximum_lv!(C, A)
    if F !== nothing
        log_num_sum = sum(A[n, X[n, k] + 1] for n in axes(A, 1))
        sumC = LoopVectorization.vsum(C)
    end


    fill!(B, zero(eltype(B)))
    LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
        val = exp(A[n, m] - C[n])
        A[n, m] = val
        B[n] += val
    end

    if F !== nothing
        sumB = LoopVectorization.vsum(log, B)
        loglik = log_num_sum - sumC - sumB
    end


    if gradient !== nothing && hessian !== nothing
        LoopVectorization.@tturbo for n in 1:N
            Asum  = zero(eltype(A))
            A²sum = zero(eltype(A))
            for m in 1:M-1
                Asum  +=     m * A[n, m+1]
                A²sum += m * m * A[n, m+1]
            end
            𝔼ₙₖm  = Asum  / B[n]
            𝔼ₙₖm² = A²sum / B[n]
            helper_result[n] = X[n, k] - 𝔼ₙₖm
            Var_m[n]         = 𝔼ₙₖm² - abs2(𝔼ₙₖm)
        end
    end

    if gradient !== nothing
        # @show size(gradient), size(θ), size(helper_result), size(active_α_idx), size(view(θ, :, active_α_idx)')
        # mul!(gradient, view(θ, :, active_α_idx)', helper_result)
        # A_mul_B!(gradient, view(θ, :, active_α_idx)', helper_result)
        A_mul_B!(gradient, θ, helper_result, active_α_idx)

    end

    if hessian !== nothing
        fill!(hessian, zero(eltype(hessian)))
        # LoopVectorization.@turbo
        for q1 in axes(hessian, 1)
            for q2 in q1:size(hessian, 2)
                qθ1 = active_α_idx[q1]
                qθ2 = active_α_idx[q2]
                # hessian[q1, q2] = zero(eltype(hessian))
                val = zero(eltype(hessian))
                for n in axes(θ, 1)
                    val -= Var_m[n] * θ[n, qθ1] * θ[n, qθ2]
                end
                hessian[q1, q2] = val
                if q1 != q2
                    hessian[q2, q1] = val
                end
            end
        end
    end

    F === nothing || return loglik
    nothing
end
=#
function loglik_grad_hess!(F, gradient, hessian, α, θ, b, k, ℓπ::LogTargetDensityMGPCMManGrad, active_α_idx=eachindex(α))#,
    # X_sorted_vec = nothing, starts = nothing)

    M = size(b, 2)
    N = size(θ, 1)
    X = ℓπ.X

    A = ℓπ.A
    B = ℓπ.B
    C = ℓπ.C

    helper_result = view(ℓπ.helper_grad_NK, :, 1)
    Var_m = view(ℓπ.helper_grad_NK, :, 2)
    # helper_mem    = ℓπ.helper_grad_M

    A_mul_B!(B, θ, α)

    fill!(view(A, :, 1), -b[k, 1])
    LoopVectorization.@tturbo for m in 2:M, n in 1:N
        A[n, m] = (m - 1) * B[n] - b[k, m]
    end

    # @fastmath maximum!(C, A)
    custom_maximum_lv!(C, A)
    if F !== nothing
        log_num_sum = zero(eltype(A))
        # NOTE: this is cache unfriendly!
        # we could also pre-sort X[:, k] and then loop within the column, i.e.,
        #
        # X_sorted = [findall(==(m), view(X, :, k)) for m in 0:M-1, k in axes(X, 2)] # do this beforehand
        # X_sorted_k = view(X_sorted, :, k)
        # @inbounds for m in axes(X_sorted, 1)
        #     # log_num_sum += VectorizedReduction.vtsum(view(A, X_sorted[m, k], m))
        #     # log_num_sum += VectorizedReduction.vsum(n -> A[n, m], X_sorted[m, k])
        #     # log_num_sum += LoopVectorization.vsum(n -> A[n, m], X_sorted[m, k])
        #     # LoopVectorization.@turbo
        #     @simd for i in eachindex(X_sorted[m, k])
        #         n = X_sorted[m, k][i]
        #         log_num_sum += A[n, m]
        #     end
        # end
        # fill!(helper_mem, zero(eltype(A)))
        # @inbounds Threads.@threads for m in 1:M
        #     first = starts[m,     k] + 1
        #     last  = starts[m + 1, k]
        #     range = first:last
        #     helper_mem[m] = zero(eltype(A))
        #     # LoopVectorization.@turbo
        #     for i in eachindex(range)
        #         i = first + i - 1#range[i]
        #         n = X_sorted_vec[i]
        #         helper_mem[m] += A[n, m]
        #         # log_num_sum += A[n, m]
        #     end
        # end
        # log_num_sum += sum(helper_mem)
        #
        LoopVectorization.@tturbo for n in LoopVectorization.indices(A, 1)
            log_num_sum += A[n, X[n, k]+1]
        end
        sumC = LoopVectorization.vsum(C)
    end


    fill!(B, zero(eltype(B)))
    LoopVectorization.@tturbo for m in LoopVectorization.indices(A, 2), n in LoopVectorization.indices(A, 1)
        val = exp(A[n, m] - C[n])
        A[n, m] = val
        B[n] += val
    end

    if F !== nothing
        sumB = VectorizedReduction.vtsum(log, B)
        loglik = log_num_sum - sumC - sumB
    end


    if gradient !== nothing || hessian !== nothing
        LoopVectorization.@tturbo for n in 1:N
            invB = 1 / B[n]
            Asum = zero(eltype(A))
            A²sum = zero(eltype(A))
            for m in 1:M-1
                val = m * A[n, m+1]
                Asum += val
                A²sum += m * val
            end
            𝔼ₙₖm = Asum * invB
            𝔼ₙₖm² = A²sum * invB
            helper_result[n] = X[n, k] - 𝔼ₙₖm
            Var_m[n] = 𝔼ₙₖm² - 𝔼ₙₖm * 𝔼ₙₖm
        end
    end

    if gradient !== nothing
        # mul!(gradient, view(θ, :, active_α_idx)', helper_result)
        A_mul_B!(gradient, θ, helper_result, active_α_idx)
    end

    if hessian !== nothing
        fill!(hessian, zero(eltype(hessian)))
        # LoopVectorization.@turbo
        for q1 in axes(hessian, 1)
            LoopVectorization.@tturbo for q2 in q1:size(hessian, 2)
                qθ1 = active_α_idx[q1]
                qθ2 = active_α_idx[q2]
                val = zero(eltype(hessian))
                for n in axes(θ, 1)
                    val -= Var_m[n] * θ[n, qθ1] * θ[n, qθ2]
                end
                hessian[q1, q2] = val
                # if q1 != q2
                hessian[q2, q1] = val
                # end
            end
        end
    end

    F === nothing || return loglik
    nothing
end

# #
# N, K, M, Q = 15000, 20, 5, 2
# X, parameters = simulate_gpcm(N, K, M, Q)
# ℓπ = LogTargetDensityMGPCMManGrad(X, M, Q)
# k = 3
# αk = parameters.α[k, :]
# active_α_idx = collect(1:Q)

# function f_rep(αk, θ, b, k, ℓπ, active_α_idx)
#     return loglik_new4_α(αk, θ, b, k, ℓπ),
#         grad_loglik_new4_α(αk, θ, b, k, ℓπ, active_α_idx),
#         hessian_loglik_new4_α(αk, θ, parameters.b, k, ℓπ, active_α_idx)
# end
# function f_rep!!(grad, hess, αk, θ, b, k, ℓπ, active_α_idx)
#     return loglik_new4_α(αk, θ, b, k, ℓπ),
#         grad_loglik_new4_α!(grad, αk, θ, b, k, ℓπ, active_α_idx),
#         hessian_loglik_new4_α!(hess, αk, θ, parameters.b, k, ℓπ, active_α_idx)
# end
# e0 = f_rep(αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx)
# e1 = loglik_grad_hess(αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx)
# e0 .≈ e1
# # # @code_warntype loglik_grad_hess(αk, parameters.θ, parameters.b, k, ℓπ, 1:2)

# X_sorted = [findall(==(m), view(X, :, k)) for m in 0:M-1, k in axes(X, 2)]
# X_sorted_vec = reduce(vcat, X_sorted)
# # starts = fill(0, M, size(X, 2) + 1)
# # starts = [0; cumsum(length.(X_sorted[:, 1]))]

# starts = fill(0, M+1, size(X, 2))
# from = 0
# for k in axes(X, 2)
#     starts[1, k] = from
#     for m in 1:M
#         starts[m+1, k] = starts[m, k] + length(X_sorted[m, k])
#     end
#     from = starts[M+1, k]
# end
# all(X_sorted[i, k] == X_sorted_vec[starts[i, k]+1 : starts[i+1, k]] for i in 1:M, k in 1:K)
# [X_sorted[i, k] == X_sorted_vec[starts[i, k]+1 : starts[i+1, k]] for i in 1:M, k in 1:K]

# #= TODO: pass
#     X_sorted_vec, starts
#     to loglik_grad_hess_new!
#     and then do

#     @inbounds for m in 0:M-1
#         first = starts[m+1, k]
#         last = starts[m+1, k+1] - 1
#         LoopVectorization.@turbo for i in first:last
#             n = inds[i]
#             log_num_sum += A[n, m]
#         end
#     end
#     per chatgpts suggestion
# end
# =#

# #
# active_α_idx = collect(1:Q)
# grad, hess = similar(αk), similar(αk, length(αk), length(αk))
# e0 = copy.(f_rep!!(grad, hess, αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx))
# e1 = loglik_grad_hess!(zero(eltype(αk)), grad, hess, αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx), copy(grad), copy(hess)
# e2 = loglik_grad_hess_new!(zero(eltype(αk)), grad, hess, αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx, X_sorted_vec, starts), copy(grad), copy(hess)
# e0 .≈ e1 .≈ e2

# b0 = @benchmark f_rep!!(                              $grad, $hess, $αk, $parameters.θ, $parameters.b, $k, $ℓπ, $active_α_idx)
# b1 = @benchmark loglik_grad_hess!(zero(eltype($αk)), $grad, $hess, $αk, $parameters.θ, $parameters.b, $k, $ℓπ, $active_α_idx)
# b2 = @benchmark loglik_grad_hess_new!(zero(eltype($αk)), $grad, $hess, $αk, $parameters.θ, $parameters.b, $k, $ℓπ, $active_α_idx, $X_sorted_vec, $starts)
# display.((b0, b1, b2))
# judge(median(b1), median(b0))
# judge(median(b2), median(b1))
# @profview for _ in 1:100 loglik_grad_hess!(zero(eltype(αk)), grad, hess, αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx) end
# @profview for _ in 1:1000 loglik_grad_hess_new!(zero(eltype(αk)), grad, hess, αk, parameters.θ, parameters.b, k, ℓπ, active_α_idx) end
# #

# TODO: 185.286 μs for loglik_grad_hess!... so for 36 items that would be 6.67 ms
# this is faster than the custom version that computes the entire gradient, no?
# how can that be??

# Optim.optimize(Optim.only_fgh!(fgh!), [0., 0.], Optim.Newton())


# import DifferentiationInterface
# N, K, M, Q = 500, 20, 5, 2
# X, parameters = simulate_gpcm(N, K, M, Q)
# ℓπ = LogTargetDensityMGPCMManGrad(X, M, Q)

# k = 6
# loglik_new4_α(parameters.α[k, :], parameters.θ, β2b(parameters.β), k, ℓπ)
# # backend = DifferentiationInterface.AutoMooncake(; config = nothing)
# backend = DifferentiationInterface.AutoForwardDiff()
# α_test = parameters.α[k, :]
# DIf = x -> loglik_new4_α(x, parameters.θ, parameters.b, k, ℓπ)
# prep = DifferentiationInterface.prepare_gradient(DIf, backend, zero(α_test))
# grad = similar(α_test)
# hess = similar(α_test, Q, Q)

# DifferentiationInterface.gradient(DIf, backend, α_test)
# grad_loglik_new4_α(parameters.α[k, :], parameters.θ, parameters.b, k, ℓπ)

# bg0 = @benchmark DifferentiationInterface.gradient($DIf, $backend, $α_test)
# bg1 = @benchmark grad_loglik_new4_α($α_test, $parameters.θ, $parameters.b, $k, $ℓπ)
# bg0p = @benchmark DifferentiationInterface.gradient!($DIf, $grad, $prep, $backend, $α_test)
# bg1p = @benchmark grad_loglik_new4_α!($grad, $α_test, $parameters.θ, $parameters.b, $k, $ℓπ)

# preph = DifferentiationInterface.prepare_hessian(DIf, backend, zero(α_test))
# DifferentiationInterface.hessian(DIf, backend, α_test)
# hessian_loglik_new4_α(α_test, parameters.θ, parameters.b, k, ℓπ)
# bh0 = @benchmark DifferentiationInterface.hessian($DIf, $backend, $α_test)
# bh1 = @benchmark hessian_loglik_new4_α($α_test, $parameters.θ, $parameters.b, $k, $ℓπ)
# bh0p = @benchmark DifferentiationInterface.hessian!($DIf, $hess, $preph, $backend, $α_test)
# bh1p = @benchmark hessian_loglik_new4_α!($hess, $α_test, $parameters.θ, $parameters.b, $k, $ℓπ)

# DifferentiationInterface.hessian(DIf, backend, α_test)
# hessian_loglik_new4_α(α_test, parameters.θ, parameters.b, k, ℓπ)



"""
Custom version plugin for MCMC sampling.
That does not store all posterior samples.
Specifically, it uses OnlineStats.Moments for θ and store the samples of the other parameters.
This function is not generic, but specific for the gpcm.
The function is adapted from https://github.com/TuringLang/AbstractMCMC.jl/blob/fdaa0ebce22ce227b068e847415cd9ee0e15c004/src/sample.jl#L255-L367
"""
function mcmcsample_custom(
    rng::Random.AbstractRNG,
    model::AbstractMCMC.AbstractModel,
    sampler::AbstractMCMC.AbstractSampler,
    N::Integer;
    progress=AbstractMCMC.PROGRESS[],
    progressname="Sampling",
    callback=nothing,
    num_warmup::Int=0,
    discard_initial::Int=num_warmup,
    thinning=1,
    # chain_type::Type=Any,
    chain_type::Type=MCMCChains.Chains,
    initial_state=nothing,
    store_θ::Bool=false,
    kwargs...,
)
    # Check the number of requested samples.
    N > 0 || error("the number of samples must be ≥ 1")
    discard_initial >= 0 || throw(ArgumentError("number of discarded samples must be non-negative"))
    num_warmup >= 0 || throw(ArgumentError("number of warm-up samples must be non-negative"))
    Ntotal = thinning * (N - 1) + discard_initial + 1
    Ntotal >= num_warmup || throw(ArgumentError("number of warm-up samples exceeds the total number of samples"))

    # Determine how many samples to drop from `num_warmup` and the
    # main sampling process before we start saving samples.
    discard_from_warmup = min(num_warmup, discard_initial)
    keep_from_warmup = num_warmup - discard_from_warmup

    # Start the timer
    start = time()
    local state

    oldhash = nothing
    no_the_same = 0
    no_the_same_cur_limit = 20
    no_the_same_limit = 20

    ℓπ = model.args.ℓπ
    keep = if model isa DynamicPPL.Model{typeof(gpcm_test_custom_rrule_item_selection)}
        if store_θ
            [ℓπ.rβ; ℓπ.rθ; first(ℓπ.rα_offdiag):last(ℓπ.rα_diag)+length(ℓπ.rα_offdiag)]
        else
            [ℓπ.rβ; first(ℓπ.rα_offdiag):last(ℓπ.rα_diag)+length(ℓπ.rα_offdiag)]
        end
    else
        if store_θ
            [ℓπ.rβ; ℓπ.rθ; ℓπ.rα_offdiag; ℓπ.rα_diag]
        else
            [ℓπ.rβ; ℓπ.rα_offdiag; ℓπ.rα_diag]
        end
    end
    onlinestats_idx = ℓπ.rθ
    stats_θ = OnlineStatsBase.Group([OnlineStatsBase.Moments(zeros(4), OnlineStatsBase.EqualWeight(), 0) for _ in 1:ℓπ.N, _ in 1:ℓπ.Q])

    # Initialise progress bar
    if progress === true
        progress = AbstractMCMC.CreateNewProgressBar(progressname)
    elseif progress === false
        progress = AbstractMCMC.NoLogging()
    end

    AbstractMCMC.@maybewithricherlogger begin

        AbstractMCMC.init_progress!(progress)
        # Determine threshold values for progress logging
        # (one update per 0.5% of progress)
        if progress
            threshold = Ntotal ÷ 200
            next_update = threshold
        end

        # Obtain the initial sample and state.
        sample, state = if num_warmup > 0
            if initial_state === nothing
                AbstractMCMC.step_warmup(rng, model, sampler; kwargs...)
            else
                AbstractMCMC.step_warmup(rng, model, sampler, initial_state; kwargs...)
            end
        else
            if initial_state === nothing
                AbstractMCMC.step(rng, model, sampler; kwargs...)
            else
                AbstractMCMC.step(rng, model, sampler, initial_state; kwargs...)
            end
        end

        # Run callback.
        callback === nothing || callback(rng, model, sampler, sample, state, 0; kwargs...)

        samples_hash = hash(sample)
        if samples_hash == oldhash
            no_the_same += 1
            if no_the_same > no_the_same_cur_limit
                error("The same sample was generated more than $no_the_same_cur_limit times in a row. Please check your model.")
                no_the_same_cur_limit += no_the_same_limit
            end
        else
            oldhash = samples_hash
            no_the_same = 0
            no_the_same_cur_limit = no_the_same_limit
        end

        # Update the progress bar.
        itotal = 1
        if progress && itotal >= next_update
            ProgressLogging.@logprogress itotal / Ntotal
            next_update = itotal + threshold
        end

        # Discard initial samples.
        for j in 1:discard_initial
            # Obtain the next sample and state.
            sample, state = if j ≤ num_warmup
                AbstractMCMC.step_warmup(rng, model, sampler, state; kwargs...)
            else
                AbstractMCMC.step(rng, model, sampler, state; kwargs...)
            end

            # Update the progress bar.
            if progress && (itotal += 1) >= next_update
                ProgressLogging.@logprogress itotal / Ntotal
                next_update = itotal + threshold
            end
        end

        # Run callback.
        callback === nothing || callback(rng, model, sampler, sample, state, 1; kwargs...)

        # Save the sample.
        sample_for_saving = Turing.Inference.Transition(sample.θ[keep], sample.lp, sample.stat) # MODIFIED LINES
        samples = AbstractMCMC.samples(sample_for_saving, model, sampler, N; kwargs...)
        samples = AbstractMCMC.save!!(samples, sample_for_saving, 1, model, sampler, N; kwargs...)

        # Update the OnlineStats.Moments with the current sample.
        for (i, j) in enumerate(onlinestats_idx)
            OnlineStatsBase.fit!(stats_θ.stats[i], sample.θ[j][2])
        end

        # Step through the sampler.
        for i in 2:N
            # Discard thinned samples.
            for _ in 1:(thinning-1)
                # Obtain the next sample and state.
                sample, state = if i ≤ keep_from_warmup
                    AbstractMCMC.step_warmup(rng, model, sampler, state; kwargs...)
                else
                    AbstractMCMC.step(rng, model, sampler, state; kwargs...)
                end

                # Update progress bar.
                if progress && (itotal += 1) >= next_update
                    # ProgressLogging.@logprogress itotal / Ntotal
                    next_update = itotal + threshold
                end
            end

            # Obtain the next sample and state.
            sample, state = if i ≤ keep_from_warmup
                AbstractMCMC.step_warmup(rng, model, sampler, state; kwargs...)
            else
                AbstractMCMC.step(rng, model, sampler, state; kwargs...)
            end

            # Run callback.
            callback === nothing || callback(rng, model, sampler, sample, state, i; kwargs...)

            # Save the sample.
            sample_for_saving = Turing.Inference.Transition(sample.θ[keep], sample.lp, sample.stat) # MODIFIED LINES
            samples = AbstractMCMC.save!!(samples, sample_for_saving, i, model, sampler, N; kwargs...)

            # Update the OnlineStats.Moments with the current sample.
            for (i, j) in enumerate(onlinestats_idx)
                OnlineStatsBase.fit!(stats_θ.stats[i], sample.θ[j][2])
            end

            # Update the progress bar.
            if progress && (itotal += 1) >= next_update
                ProgressLogging.@logprogress itotal / Ntotal
                next_update = itotal + threshold
            end
        end
    end

    # Get the sample stop time.
    stop = time()
    duration = stop - start
    stats = AbstractMCMC.SamplingStats(start, stop, duration)

    returnval = AbstractMCMC.bundle_samples(
        samples,
        model,
        sampler,
        state,
        chain_type;
        stats=stats,
        discard_initial=discard_initial,
        thinning=thinning,
        kwargs...,
    )

    # add onlinestats results to the info field
    returnval = MCMCChains.setinfo(returnval, merge(returnval.info, (; stats_θ=stats_θ)))

    return returnval
end



"""
    find_initial_values(ℓπ_full, reverse_coded=Int[], verbose=true)

Compute initial parameter values for a generalized partial credit model.

# Arguments
- `ℓπ_full`: Input data or parameter matrix used for initialization.
- `reverse_coded`: An optional vector of indices indicating which items are reverse coded. Defaults to an empty integer array.
- `verbose`: A boolean flag to control the verbosity of output. Defaults to `true`.

# Returns
Returns a vector of initial values for model parameters

# Notes
This function is useful for setting up starting values before fitting a generalized partial credit model, especially when some items are reverse coded.

"""
function find_initial_values(ℓπ_full, reverse_coded=Int[], verbose=true)

    optim_fn = let
        fg! = (F, G, x) -> begin
            logjoint, grad = LogDensityProblems.logdensity_and_gradient(ℓπ_full, x)
            if G !== nothing
                G .= grad
                G .*= -1
            end
            return F === nothing ? nothing : -logjoint
        end
        Optim.only_fg!(fg!)
    end
    θ_init0 = rand(ℓπ_full.dim)
    θ_init0[ℓπ_full.rα_diag] .= 0.0
    for (i0, i) in enumerate(ℓπ_full.rα_offdiag)
        q = i0 < ℓπ_full.K ? 1 : 2
        k = i_to_k(i0, ℓπ_full.Q, ℓπ_full.K)
        does_load = isodd(k) && isone(q) || (iseven(k) && !isone(q))
        is_reversed = k ∈ reverse_coded
        θ_init0[i] = does_load * (is_reversed ? -1 : 1)
    end
    # if isinteractive()
    #     # plot the factor loadings
    #     let θ = θ_init0
    #         α_diag_init    = θ[ℓπ_full.rα_diag]
    #         α_offdiag_init = θ[ℓπ_full.rα_offdiag]
    #         α_init         = Λ_from_diag_and_offdiag(exp.(α_diag_init), α_offdiag_init)
    #         plot_factor_loadings(α_init, reverse_coded)
    #     end
    # end
    # three optimization steps
    # 1. θ & b conditional on α_diag, α_offdiag
    # 2. α_diag, α_offdiag conditional on θ & b

    optim_fnθb = let x0 = zeros(ℓπ_full.dim)
        x0[ℓπ_full.rα_diag] .= θ_init0[ℓπ_full.rα_diag]
        x0[ℓπ_full.rα_offdiag] .= θ_init0[ℓπ_full.rα_offdiag]
        fg! = (F, G, x) -> begin
            rθ = ℓπ_full.rθ
            rb = ℓπ_full.rβ
            x0[1:last(rθ)] .= x
            logjoint, grad = LogDensityProblems.logdensity_and_gradient(ℓπ_full, x0)
            if G !== nothing
                G .= @view(grad[1:last(rθ)])
                G .*= -1
            end
            return F === nothing ? nothing : -logjoint
        end
        Optim.only_fg!(fg!)
    end

    verbose && log_message("First optimization step")

    optim_res1 = Optim.optimize(
        optim_fnθb,
        θ_init0[1:last(ℓπ_full.rθ)],
        # Optim.GradientDescent(),
        Optim.LBFGS(),
        Optim.Options(
            # x_abstol = 1e-6,
            x_reltol=1e-6,
            # f_abstol = 1e-6,
            # f_reltol = 1e-6,
            g_abstol=1e-6,
            f_calls_limit=2000,
            g_calls_limit=2000,
            iterations=2000,
            show_trace=true,
            show_every=50,
        )
    )

    θ_init0[1:last(ℓπ_full.rθ)] .= Optim.minimizer(optim_res1)

    verbose && log_message("Second optimization step")

    optim_res2 = Optim.optimize(
        optim_fn,
        θ_init0,
        # Optim.GradientDescent(),
        Optim.LBFGS(),
        Optim.Options(
            # x_abstol = 1e-6,
            x_reltol=1e-6,
            # f_abstol = 1e-6,
            # f_reltol = 1e-6,
            g_abstol=1e-6,
            f_calls_limit=5000,
            g_calls_limit=5000,
            iterations=3000,
            show_trace=true,
            show_every=50,
        )
    )

    # optim_res
    θ_init = Optim.minimizer(optim_res2)

    # rescale so that the latent variable has sd 1
    θ_inits = reshape(@view(θ_init[ℓπ_full.rθ]), ℓπ_full.N, ℓπ_full.Q)
    θ_init_mean_sds = mean_and_std.(eachcol(θ_inits))
    θ_init_mult = 1.0 ./ map(x -> x[2], θ_init_mean_sds)
    α_init_mult = map(x -> x[2], θ_init_mean_sds)
    α_init = Λ_from_diag_and_offdiag(θ_init[ℓπ_full.rα_diag], θ_init[ℓπ_full.rα_offdiag])
    α_init = @view(θ_init[ℓπ_full.rα_diag])
    α_offdiag_init = @view(θ_init[ℓπ_full.rα_offdiag])

    θ2_init = rescale_initial_values!(θ_init, ℓπ_full, θ_init_mult, α_init_mult)
    return θ2_init
end

#endregion

#region Turing models generalized partial credit model

@model function gpcm(X, N, K, M, Q)

    # N observations
    # K items
    # M categories
    # Q factors

    β ~ filldist(Normal(), K, M - 1)
    b = β2b(β)

    θ ~ filldist(Normal(), N, Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    # γ ~ filldist(Bernoulli(0.5), E_offdiag)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    α_offdiag ~ filldist(Normal(), E_offdiag)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4(X, α, θ, b)

end

@model function gpcm_test(X, N, K, M, Q)

    # N observations
    # K items
    # M categories
    # Q factors

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    α_offdiag ~ MvNormal(FillArrays.Zeros(E_offdiag), I)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4(X, α, θ, b)

end

@model function gpcm_test_no_custom_rrule(ℓπ::LΠ) where {LΠ<:LogTargetDensityMGPCMManGrad}

    # N observations
    # K items
    # M categories
    # Q factors
    (; N, K, Q, M, E_diag, E_offdiag) = ℓπ

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    α_offdiag ~ MvNormal(FillArrays.Zeros(E_offdiag), I)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4(ℓπ.X, α, θ, b)

end


@model function gpcm_test_custom_rrule(ℓπ::LΠ) where {LΠ<:LogTargetDensityMGPCMManGrad}

    # N observations
    # K items
    # M categories
    # Q factors
    (; N, K, Q, M, E_diag, E_offdiag) = ℓπ

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    α_offdiag ~ MvNormal(FillArrays.Zeros(E_offdiag), I)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4_with_rrule(α, θ, b, ℓπ)

end

@model function gpcm_test3(X, N, K, M, Q, σ_a=1.0, σ_b=I, σ_θ=1.0)

    # β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    # b = β2b(β)

    β ~ filldist(MvNormal(FillArrays.Zeros(M - 1), inv(σ_b)), K)
    β2 = σ_b * β
    b = β2b(β2')


    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I / sqrt(σ_θ)), Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    # m = 5 / 3
    # v = 1 / 3
    # ig_a = abs2(m) / v + 2
    # ig_b = m * (ig_a - 1)

    α_offdiag ~ MvNormal(FillArrays.Zeros(E_offdiag), I / sqrt(σ_a))
    # α_diag    ~ filldist(InverseGamma(ig_a, ig_b), E_diag)
    # α_diag0   ~ MvNormal(FillArrays.Zeros(E_diag), I / sqrt(σ_a))
    # α_diag    = exp.(α_diag0)
    α_diag ~ filldist(LogNormal(0, inv(σ_a)), E_diag)


    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)# ./ σ_a

    @addlogprob! loglik_new4(X, α .* σ_a, θ .* σ_θ, b)

end

@model function gpcm_test2(X, N, K, M, Q, ℓπ)

    # N observations
    # K items
    # M categories
    # Q factors

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    α_offdiag ~ MvNormal(FillArrays.Zeros(E_offdiag), I)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4(X, α, θ, b)

end

@model function gpcm_item_selection(X, N, K, M, Q)

    # N observations
    # K items
    # M categories
    # Q factors

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    E_all = K * Q - (Q * (Q - 1) ÷ 2) # all elements of Λ
    E_diag = Q                         # diagonal elements of Λ
    E_offdiag = E_all - E_diag            # off-diagonal elements of Λ

    γ ~ filldist(Bernoulli(0.5), E_offdiag)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    sᵧ = Int(sum(γ))
    α_offdiag ~ SpikeAndSlabPrior(Int.(γ), MvNormal(FillArrays.Zeros(sᵧ), I))

    # α_offdiag ~ filldist(Normal(), E_offdiag)
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4(X, α, θ, b)

end

@model function gpcm_test_custom_rrule_item_selection(ℓπ::LΠ) where {LΠ<:LogTargetDensityMGPCMManGrad}

    (; N, K, Q, M, E_diag, E_offdiag) = ℓπ

    β ~ filldist(MvNormal(FillArrays.Zeros(K), I), M - 1)
    b = β2b(β)

    θ ~ filldist(MvNormal(FillArrays.Zeros(N), I), Q)

    γ ~ filldist(Bernoulli(0.5), E_offdiag)

    m = 5 / 3
    v = 1 / 3
    ig_a = abs2(m) / v + 2
    ig_b = m * (ig_a - 1)

    sᵧ = Int(sum(γ))
    α_offdiag ~ SpikeAndSlabPrior(Int.(γ), MvNormal(FillArrays.Zeros(sᵧ), I))
    α_diag ~ filldist(InverseGamma(ig_a, ig_b), E_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    @addlogprob! loglik_new4_with_rrule(α, θ, b, ℓπ)

end



#endregion

#region functions block laplace proposal
struct LaplaceProposalHelper{T<:LogTargetDensityMGPCMManGrad} <: AbstractParameterProposal{Distributions.Multivariate}
    θ::Matrix{Float64}
    β::Matrix{Float64}
    α_current::Vector{Float64}
    γ_current::Vector{Int}
    ℓπ::T
    blockindices::Vector{Vector{Int}}
    # mutable fields
    has_cache::Base.RefValue{Bool}
    within_move::Base.RefValue{Bool}
    k::Base.RefValue{Int}
    D::Vector{Pair{Vector{Int},SpikeAndSlabPrior{Vector{Int},FullNormal}}}
end

function LaplaceProposalHelper(model::DynamicPPL.Model)
    ℓπ = model.args.ℓπ
    vari = VarInfo(model)
    β = vari[@varname(β)]
    θ = vari[@varname(θ)]
    α_current = Vector{Float64}(undef, ℓπ.Q)
    γ_current = Vector{Int}(undef, ℓπ.Q)
    β2b!(ℓπ.b, β)
    D = [
        γ_current => SpikeAndSlabPrior(γ_current, MvNormal(FillArrays.zeros(ℓπ.Q), diagm(ones(ℓπ.Q))))
        for _ in 1:ℓπ.E_offdiag
    ]

    blockindices = Vector{Vector{Int}}(undef, ℓπ.K - 1)
    for i in 1:ℓπ.K-1
        blockindices[i] = [i]
        for j in 1:min(i - 1, ℓπ.Q - 1)
            push!(blockindices[i], blockindices[i][end] + (ℓπ.K - j - 1))
        end
    end
    # LaplaceProposalHelper(θ, β, α_current, γ_current, ℓπ, blockindices, Ref{Int}(0), Ref{Bool}(true), Ref(D))
    LaplaceProposalHelper(θ, β, α_current, γ_current, ℓπ, blockindices, Ref{Bool}(false), Ref{Bool}(false), Ref{Int}(0), D)
end

function _logjoint_ratio(lph::LaplaceProposalHelper, ::Nothing, proposal_γ, proposal_θ, current_γ, current_θ, current_log_p, i, computes_full_logjoint::Bool)
    idx = lph.blockindices[lph.k[]]
    # TODO: how did this ever work?
    # γ_current has length Q,
    # but proposal_γ has length Q - (K <= Q ? Q - K : 0)
    # @show idx, lph.k[], lph.blockindices[lph.k[]]
    for i in eachindex(idx)
        lph.γ_current[i] = proposal_γ[idx[i]]
    end
    if length(idx) < length(lph.γ_current)
        Q = length(lph.γ_current)
        Qk = length(idx)
        lph.γ_current[Qk+1] = 1
        for i in Qk+2:Q
            lph.γ_current[i] = 0
        end
    end
    # lph.γ_current .= proposal_γ[idx]
    log_num = logjoint2(proposal_θ[idx], lph, true)

    for i in eachindex(idx)
        lph.γ_current[i] = current_γ[idx[i]]
    end
    if length(idx) < length(lph.γ_current)
        Q = length(lph.γ_current)
        Qk = length(idx)
        lph.γ_current[Qk+1] = 1
        for i in Qk+2:Q
            lph.γ_current[i] = 0
        end
    end
    # lph.γ_current .= current_γ[idx]
    log_den = logjoint2(current_θ[idx], lph, true)
    return log_num - log_den, NaN
end

#TODO: not clear that this method is more specific than the defaults!
# function _moms_get_f(alg::MOMS{<:Any, <:Any, <:LaplaceProposalHelper, <:Any, <:Any, <:Any}, ::DynamicPPL.Sampler{<:MOMS}, model::DynamicPPL.Model, vi::DynamicPPL.AbstractVarInfo, rng::Random.AbstractRNG)
function _moms_get_f(alg::MOMS{<:Any,<:Any,<:LaplaceProposalHelper,<:Any,<:Any,<:Any}, ::MOMS, model::DynamicPPL.Model, vi::DynamicPPL.AbstractVarInfo, rng::Random.AbstractRNG)
    @debug "LaplaceProposalHelper: _moms_get_f"
    lph = alg.proposal_θ
    setup!(lph, model)
    return nothing, false
end

function _varinfo_from_model(model::DynamicPPL.Model)
    return model.context.global_varinfo[]
    # if model.context isa DynamicPPL.DefaultContext
    #     return VarInfo(model)
    # else
    #     return model.context.global_varinfo[]
    # end
end
function setup!(lph::LaplaceProposalHelper, model)
    vi = _varinfo_from_model(model)
    lph.θ .= vi[@varname(θ)]
    lph.β .= vi[@varname(β)]
    lph.ℓπ.α_diag .= vi[@varname(α_diag)]
    β2b!(lph.ℓπ.b, lph.β)
    return
end

_needs_parameter_update(d_proposal_θᵢ::LaplaceProposalHelper, current_γ, i) = any(isone, view(current_γ, d_proposal_θᵢ.blockindices[i]))
# setup_within!(lph::LaplaceProposalHelper, i)  = lph.k[] = i_to_k(i, lph.ℓπ.Q, lph.ℓπ.K)
# setup_between!(lph::LaplaceProposalHelper, k) = lph.k[] = k

function get_proposal_dist_γᵢ_θᵢ(dproposal_γ, lph::LaplaceProposalHelper, i::Integer)
    lph.k[] = i_to_k(i, lph.ℓπ.Q, lph.ℓπ.K) - 1 # subtract 1 because lph.blockindices contains K - 1 items
    get_proposal_dist_γᵢ(dproposal_γ, i), lph
end

function get_proposal_dist_θᵢ(lph::LaplaceProposalHelper, i::Integer)
    # setup_within!(dproposal_θ, i)
    lph.k[] = i
    lph
end


function initialize_proposal_pre_within!(lph::LaplaceProposalHelper)
    lph.within_move[] = true
end
function finalize_proposal_post_within!(lph::LaplaceProposalHelper)
    lph.has_cache[] = false
    lph.within_move[] = false
end
function initialize_proposal_pre_between!(lph::LaplaceProposalHelper)
    lph.has_cache[] = false
    lph.within_move[] = false
end
function finalize_proposal_post_between!(lph::LaplaceProposalHelper)
    lph.has_cache[] = true
end


# function setup_within!(lph::LaplaceProposalHelper, k)
#     lph.k[] = k
# end
# function setup_between!(lph::LaplaceProposalHelper, i)
#     lph.k[] = i_to_k(i, lph.ℓπ.Q, lph.ℓπ.K) - 1 # subtract 1 because lph.blockindices contains K - 1 items
# end

# _iterate_between(alg.proposal_γ, alg.proposal_θ::AbstractVector{}, current_γ, current_θ)
_iterate_within(proposal_γ::Union{AbstractModelProposal,AbstractVector{<:AbstractModelProposal}}, proposal_θ::LaplaceProposalHelper, current_γ::AbstractVector, current_θ::AbstractVector) = eachindex(proposal_θ.blockindices)

adapt!(::MOMS, ::LaplaceProposalHelper, ::Float64, args...) = nothing

function _update_params!!(lph::LaplaceProposalHelper, current_γ::AbstractVector, current_θ::AbstractVector, proposal_γ::AbstractVector, proposal_θ::AbstractVector, ::Integer, accepted::Bool)
    # must be between model move
    k = lph.k[]
    idx = lph.blockindices[k]
    # copyto!(view(current_γ, idx), view(proposal_γ, idx))
    # copyto!(view(current_θ, idx), view(proposal_θ, idx))
    if accepted
        @debug "proposal: $(current_γ[idx]) => $(proposal_γ[idx]) & $(current_θ[idx]) => $(proposal_θ[idx]) accepted"
        @debug "accepted and lph.D[$k] from key $(lph.D[k].first) to $(lph.D[end].first), $(lph.D[end].second)"
    else
        @debug "proposal: $(proposal_γ[idx]) => $(current_γ[idx]) & $(proposal_θ[idx]) => $(current_θ[idx]) rejected"
        @debug "not accepted and lph.D[$k] not updated. Cache[$k]: $(lph.D[k].first), $(lph.D[k].second)"
        lph.D[k] = lph.D[end]
    end
    for i in idx
        current_γ[i] = proposal_γ[i]
        current_θ[i] = proposal_θ[i]
    end

end
function _update_params!!(lph::LaplaceProposalHelper, current_θ::AbstractVector, proposal_θ::AbstractVector, ::Integer, ::Bool)
    # must be within model move
    idx = lph.blockindices[lph.k[]]
    for i in idx
        current_θ[i] = proposal_θ[i]
    end
    # copyto!(view(current_θ, idx), view(proposal_θ, idx))
    # copyto!(current_θ, proposal_θ)
end


function complete_α!(αₖ, γₖ, x, α_diag, length_x_equals_γₖ::Bool=false)
    # @show "begin", αₖ, γₖ, x
    if length_x_equals_γₖ
        for i in eachindex(x)
            αₖ[i] = x[i]
        end
    else
        c = 1
        for i in eachindex(γₖ)
            if isone(γₖ[i])
                αₖ[i] = x[c]
                c += 1
            else
                αₖ[i] = zero(eltype(αₖ))
            end
        end
    end
    # TODO: need to check what happens if x is shorter than αₖ
    # for i in eachindex(x)
    #     αₖ[i] = x[i]
    # end

    Q = length(α_diag)
    if length(γₖ) < Q
        αₖ[length(γₖ)+1] = α_diag[length(γₖ)+1]
        for i in length(γₖ)+2:Q
            αₖ[i] = zero(eltype(αₖ))
        end
    end
    # @show "end", αₖ, γₖ, x, length_x_equals_γₖ
end

function logjoint2(x::AbstractVector, lph::LaplaceProposalHelper, length_x_equals_γₖ::Bool=false)

    # used to evaluate logjoint_ratio, length(x) == length(γₖ)
    # and thus we do not need to use complete_α!?

    # idx = lph.blockindices[lph.k[]]
    # αₖ, γₖ = view(lph.α_current, eachindex(idx)), view(lph.γ_current, eachindex(idx))
    # complete_α!(αₖ, γₖ, x)
    # Infiltrator.@infiltrate

    # ok so
    # αₖ is always of length Q
    # γₖ is of length Q if k > Q and otherwise the no. considered loadings for selection in the row
    # x is of length sum(γₖ) if length_x_equals_γₖ is false
    #   is of length idx     if length_x_equals_γₖ is true

    k_sub_1 = lph.k[] # because α[1, :] is not in the block
    k = k_sub_1 + 1
    idx = lph.blockindices[k_sub_1]
    αₖ, γₖ = lph.α_current, view(lph.γ_current, eachindex(idx))

    complete_α!(αₖ, γₖ, x, lph.ℓπ.α_diag, length_x_equals_γₖ)
    # @show αₖ, γₖ, x

    return loglik_new4_α_noAD(αₖ, lph.θ, lph.ℓπ.b, k, lph.ℓπ) +
           logpdf(SpikeAndSlabPrior(γₖ, MvNormal(FillArrays.Zeros(sum(Int, γₖ)), I)), αₖ)# +

    # return loglik_new4_α(αₖ, lph.θ, lph.ℓπ.b, lph.k[], lph.ℓπ) +
    #     logpdf(SpikeAndSlabPrior(γₖ, MvNormal(FillArrays.Zeros(sum(Int, γₖ)), I)), αₖ)# +
    # logpdf(πγ, γₖ)
end

function logjoint_gradient!(grad, x, lph::LaplaceProposalHelper)
    # αₖ, γₖ = lph.α_current, lph.γ_current
    # complete_α!(αₖ, γₖ, x)
    k_sub_1 = lph.k[] # because α[1, :] is not in the block
    k = k_sub_1 + 1
    idx = lph.blockindices[k_sub_1]

    αₖ, γₖ = lph.α_current, view(lph.γ_current, eachindex(idx))
    complete_α!(αₖ, γₖ, x, lph.ℓπ.α_diag)
    active_α_idx = findall(isone, γₖ) # this only needs to be done once..?
    grad_loglik_new4_α!(grad, αₖ, lph.θ, lph.ℓπ.b, k, lph.ℓπ, active_α_idx)
    for i in eachindex(grad)
        grad[i] -= x[i]
    end
    return grad
end

function logjoint_hessian!(hessian, x, lph::LaplaceProposalHelper)
    # αₖ, γₖ = lph.α_current, lph.γ_current
    # complete_α!(αₖ, γₖ, x)
    k_sub_1 = lph.k[] # because α[1, :] is not in the block
    k = k_sub_1 + 1
    idx = lph.blockindices[k_sub_1]

    αₖ, γₖ = lph.α_current, view(lph.γ_current, eachindex(idx))
    complete_α!(αₖ, γₖ, x, lph.ℓπ.α_diag)

    active_α_idx = findall(isone, γₖ)
    hessian_loglik_new4_α!(hessian, αₖ, lph.θ, lph.ℓπ.b, k, lph.ℓπ, active_α_idx)
    for i in axes(hessian, 1)
        hessian[i, i] -= one(eltype(hessian))
    end
    return hessian
end

logjoint_gradient(x, lph::LaplaceProposalHelper) = logjoint_gradient!(similar(x), x, lph)
logjoint_hessian(x, lph::LaplaceProposalHelper) = logjoint_hessian!(similar(x, length(x), length(x)), x, lph)

logjoint_grad_hess(x, lph::LaplaceProposalHelper) = logjoint_grad_hess!(zero(eltype(x)), similar(x), similar(x, length(x), length(x)), x, lph)
function logjoint_grad_hess!(F, G, H, x, lph::LaplaceProposalHelper)

    # used by Optim, so length(x) == sum(γₖ)

    k_sub_1 = lph.k[] # because α[1, :] is not in the block
    k = k_sub_1 + 1
    idx = lph.blockindices[k_sub_1]
    αₖ, γₖ = lph.α_current, view(lph.γ_current, eachindex(idx))
    complete_α!(αₖ, γₖ, x, lph.ℓπ.α_diag)
    active_α_idx = findall(isone, γₖ)
    # @show active_α_idx

    # returnVal === nothing if F === nothing
    returnVal = loglik_grad_hess!(F, G, H, αₖ, lph.θ, lph.ℓπ.b, k, lph.ℓπ, active_α_idx)

    # prior contributions
    if F !== nothing
        returnVal += logpdf(SpikeAndSlabPrior(γₖ, MvNormal(FillArrays.Zeros(sum(Int, γₖ)), I)), αₖ)
        returnVal = -returnVal
    end
    if G !== nothing
        for i in eachindex(G)
            G[i] -= x[i]
            G[i] = -G[i]
        end
    end
    if H !== nothing
        for i in axes(H, 1)
            H[i, i] -= one(eltype(H))
        end
        for i in eachindex(H)
            H[i] = -H[i]
        end
    end

    return returnVal
end

# logjoint_grad(x, lph::LaplaceProposalHelper) = logjoint_grad!(zero(eltype(x)), similar(x), x, lph)
# function logjoint_grad!(F, G, x, lph::LaplaceProposalHelper)

#     idx = lph.blockindices[lph.k[]]
#     αₖ, γₖ = lph.α_current, view(lph.γ_current, eachindex(idx))
#     complete_α!(αₖ, γₖ, x, lph.ℓπ.α_diag)
#     active_α_idx = findall(isone, γₖ)

#     # returnVal === nothing if F === nothing
#     # NOTE: loglik_grad! is not implemented
#     returnVal = loglik_grad!(F, G, αₖ, lph.θ, lph.ℓπ.b, lph.k[], lph.ℓπ, active_α_idx)

#     # prior contributions
#     if F !== nothing
#         returnVal += logpdf(SpikeAndSlabPrior(γₖ, MvNormal(FillArrays.Zeros(sum(Int, γₖ)), I)), αₖ)
#     end
#     if G !== nothing
#         for i in eachindex(G)
#             G[i] -= x[i]
#         end
#     end

#     return returnVal
# end



function laplace_approximation_D(lph::LaplaceProposalHelper, start_optim)

    opts = Optim.Options(
        x_reltol=1e-4,
        f_reltol=1e-4,
        g_abstol=1e-7,
        f_calls_limit=51,
        g_calls_limit=51,
        h_calls_limit=51,
        iterations=100
    )
    # f = Base.Fix2(logjoint2, lph)
    # g! = (g, x) -> logjoint_gradient!(g, x, lph)
    # h! = (H, x) -> logjoint_hessian!(H, x, lph)
    # oo = Optim.optimize(f, g!, h!, start_optim, Optim.Newton())#, opts)

    # fg! = (F, G, x) -> logjoint_grad!(F, G, x, lph)
    # oo = Optim.optimize(Optim.only_fg!(fg!), start_optim, Optim.Newton())

    fgh! = (F, G, H, x) -> logjoint_grad_hess!(F, G, H, x, lph)
    oo = Optim.optimize(Optim.only_fgh!(fgh!), start_optim, Optim.Newton(), opts)
    # @show oo, oo.minimizer

    θ̂ = oo.minimizer
    # @show θ̂
    H = logjoint_hessian(θ̂, lph)
    # @show H
    H .*= -1
    Σ̂ = inv(Symmetric(H))

    return MvNormal(θ̂, Σ̂)

end

# N, K, M, Q = 5000, 20, 5, 2
# X, parameters = simulate_gpcm(N, K, M, Q, [4., 3.])
# parameters.α_diag
# ℓπ = LogTargetDensityMGPCMManGrad(X, M, Q)
# spl_hmc  = HMC(0.01, 20, adtype=AutoMooncake(; config=nothing))
# item_selection_model = gpcm_test_custom_rrule_item_selection(ℓπ)
# lph = LaplaceProposalHelper(item_selection_model)
# lph.k[] = 5
# lph.θ .= parameters.θ
# lph.β .= parameters.β
# lph.ℓπ.α_diag .= parameters.α_diag
# lph.γ_current .= parameters.γ_mat[lph.k[], :]
# β2b!(lph.ℓπ.b, lph.β)
# α_k = fill(-2., sum(isone.(lph.γ_current)))
# laplace_approximation_D(lph, α_k)
# # b0 = @benchmark laplace_approximation_D($lph, $α_k)
# display(b0)
# @benchmark laplace_approximation_D($lph, $α_k)
# @profview let
#     for _ in 1:100
#         laplace_approximation_D(lph, α_k)
#     end
# end

function get_laplace_D(lph::LaplaceProposalHelper, current_θ, proposal_γ, force::Bool=false)

    # Need some mechanism to know that
    # 1) the between move took place
    # 2) the last element of the block is useable
    # 3) update the kth element after accepting/ rejecting -> can be done with update_params!! or adapt! ?  both are odd names though

    k = lph.k[]
    if lph.has_cache[] # implies a between move preceded by a within move!
        @debug "proposal_γ[lph.blockindices[$k]] = $(proposal_γ[lph.blockindices[k]])"
        @debug "k = $k, lph.D[$k] = $(lph.D[k])"
        # cache_dist = lph.D[k].second
        # return lph.D[k].second
    end
    @debug "no cache, k = $k"
    idx = lph.blockindices[k]
    # this is a bit of a hack to ensure that for k < Q, γ_k only includes the lower diagonal elements
    γ_k = view(lph.γ_current, eachindex(idx))
    γ_k_cache = lph.D[k].first

    if !force && view(proposal_γ, idx) == γ_k_cache
        @debug "return lph.D[$k].second, matching γ_k_cache: $(lph.D[k])"
        return lph.D[k].second
    end

    γ_k .= proposal_γ[idx]
    # @show γ_k, idx, d_proposal_θᵢ.k[]
    θ_k_incl = view(current_θ, idx)[isone.(γ_k)]

    γ_k2 = collect(γ_k)
    @debug "computing laplace approximation for $k and $γ_k2"
    if isempty(θ_k_incl)
        D = SpikeAndSlabPrior(γ_k2, MvNormal(Float64[], Float64[;;]))
    else
        D = SpikeAndSlabPrior(γ_k2, laplace_approximation_D(lph, θ_k_incl))
    end

    #                                       between move           within move
    #                                       forward      reverse   forward      reverse
    # force                                 true         false     true         false
    # has_cache                             false        false     false/true   false/true
    # view(proposal_γ, idx) == γ_k_cache    never        never     false        true         false

    if !force && !lph.has_cache[]
        @debug "lph.D[end] = $γ_k2 => $D"
        lph.D[end] = γ_k2 => D
    else
        @debug "lph.D[$k] = $γ_k2 => $D"
        lph.D[k] = γ_k2 => D
    end

    return D
end

function propose_θ!(rng, proposal_θ, d_proposal_θᵢ::LaplaceProposalHelper, current_θ, proposal_γ, current_γ)
    D = get_laplace_D(d_proposal_θᵢ, current_θ, proposal_γ, true)
    Distributions.rand!(rng, D, view(proposal_θ, d_proposal_θᵢ.blockindices[d_proposal_θᵢ.k[]]))
end

# Overload with i argument for within-model updates
function propose_θ!(rng, proposal_θ, d_proposal_θᵢ::LaplaceProposalHelper, current_θ, proposal_γ, current_γ, i::Integer)
    D = get_laplace_D(d_proposal_θᵢ, current_θ, proposal_γ, true)
    Distributions.rand!(rng, D, view(proposal_θ, d_proposal_θᵢ.blockindices[d_proposal_θᵢ.k[]]))
end

function Distributions.logpdf(d_proposal_θᵢ::LaplaceProposalHelper, proposal_θ, current_θ, proposal_γ, current_γ)
    laplace_D = get_laplace_D(d_proposal_θᵢ, proposal_θ, proposal_γ)
    idx = d_proposal_θᵢ.blockindices[d_proposal_θᵢ.k[]] # this should be done once in setup?
    return Distributions.logpdf(laplace_D, view(proposal_θ, idx))
end


function MOMS(p::Integer,
    proposal_γ::T=Deterministic_γ_proposal(),
    proposal_θ::U=StaticRandomWalk_θ_proposal();
    warmup1::Int=1000, warmup2::Int=1000,
    f::F=nothing,
    niter::Int=0
) where {T<:AbstractModelProposal,U<:LaplaceProposalHelper,F}

    # should this be copy?
    proposal_γ2 = T[deepcopy(proposal_γ) for _ in 1:p]

    proposal_history = Matrix{Tuple{Float64,Bool}}(undef, niter + warmup1 + warmup2, 2 * p)
    fill!(proposal_history, (NaN, false))
    return MOMS{tuple(),T,U,Vector{T},U,F}(proposal_γ2, proposal_θ, warmup1, warmup2, Ref(1), zeros(Int, 4), f, proposal_history)
end
#endregion

#region dashboard/ callback

function custom_callback(rng, model, sampler, sample, state, i, dashboard_data)

    !iszero(i % dashboard_data.update_every) && return

    θ = sample.θ

    idx_α_offdiag = dashboard_data.idx_α_offdiag
    idx_α_diag = dashboard_data.idx_α_diag

    α_offdiag = map(i -> θ[i][2], idx_α_offdiag)
    α_diag = map(i -> θ[i][2], idx_α_diag)

    α = Λ_from_diag_and_offdiag(α_diag, α_offdiag)

    trace_idx = dashboard_data.trace_idx

    if isempty(dashboard_data.trace_idx)

        trace_names = dashboard_data.trace_names
        found_names = map(i -> string(first(θ[i])), eachindex(θ))

        trace_idx_new = indexin(trace_names, found_names)
        if any(isnothing, trace_idx_new)
            missing_traces = trace_names[isnothing.(trace_idx_new)]
            missing_traces_joined = join(missing_traces, ", ")
            throw(ArgumentError("The following traces were not found in the model: $(missing_traces_joined)"))
        end

        resize!(dashboard_data.trace_idx, length(trace_idx_new))
        dashboard_data.trace_idx .= trace_idx_new

    end

    trace_idx = dashboard_data.trace_idx
    trace_new = map(i -> θ[i][2], dashboard_data.trace_idx)

    callback_dashboard!(dashboard_data, α, trace_new, i)

end

function setup_dashboard(model, K, Q, trace_names, update_every=100)

    GLMakie.activate!(inline=false)
    fig = Makie.Figure()

    overall_title = Observables.Observable("Iteration 0")
    Makie.Label(fig[0, 1:2], overall_title, tellwidth=false, fontsize=22, font=:bold)

    gl1 = Makie.GridLayout(fig[1, 1])


    traces = [Observables.Observable(Float64[]) for _ in eachindex(trace_names)]
    nc = isqrt(length(traces))

    axes_gl1 = map(eachindex(traces)) do i
        ir, ic = fldmod1(i, nc)
        ax = Makie.Axis(gl1[ir, ic], title=string(trace_names[i]))
        Makie.scatter!(ax, traces[i], markersize=18)
        ax
    end
    CM.Label(gl1[end+1, :], "Iteration", tellwidth=false)

    gl2 = Makie.GridLayout(fig[1, 2])
    CM.Label(gl2[1, 0], "Factor Loading", tellheight=false, rotation=pi / 2)
    CM.Label(gl2[2, 1:2], "Item index", tellwidth=false)
    axes_gl2 = [Makie.Axis(gl2[1, i], title="α_$i") for i in 1:Q]

    dim_colors = ColorSchemes.viridis[[0., 1.]]
    cols = dim_colors[repeat(1:Q, K ÷ Q)]

    αs = [
        Observables.Observable(randn(K))
        for _ in 1:Q
    ]
    for i in eachindex(αs)
        Makie.scatter!(axes_gl2[i], 1:K, αs[i], color=cols, markersize=18)
    end

    ℓπ = model.args.ℓπ

    idx_α_diag = ℓπ.rα_diag .- length(ℓπ.rθ)
    idx_α_offdiag = ℓπ.rα_offdiag .- length(ℓπ.rθ)

    trace_idx = Int[]

    dashboard_data = (;
        traces,
        αs,
        axes_gl1,
        axes_gl2,
        overall_title,
        idx_α_offdiag,
        idx_α_diag,
        trace_idx,
        trace_names,
        update_every
    )

    callback = let dashboard_data = dashboard_data
        (rng, model, sampler, sample, state, i) -> custom_callback(rng, model, sampler, sample, state, i, dashboard_data)
    end

    # return fig, dashboard_data, callback
    return fig, callback
end

function callback_dashboard!(dashboard_data, α_new, traces_new, iteration)

    (; traces, αs, axes_gl1, axes_gl2, overall_title) = dashboard_data
    overall_title[] = "Iteration $iteration"

    map(zip(αs, eachcol(α_new))) do (α, α_new_col)
        α[] .= α_new_col
    end
    map(zip(traces, traces_new)) do (trace, trace_new)
        push!(trace[], trace_new)
        if length(trace[]) > 1000
            popfirst!(trace[])
        end
    end

    notify.(traces)
    notify.(αs)
    notify(overall_title)
    Makie.autolimits!.(axes_gl1)
    Makie.autolimits!.(axes_gl2)
end

#endregion
