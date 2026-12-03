import Random

# Detect if a distribution is a half-Cauchy(0, A), i.e., truncated(Cauchy(0, A), 0, Inf)
_is_half_cauchy(d) = false
function _is_half_cauchy(d::Distributions.Truncated)
    return d.untruncated isa Cauchy && d.lower ≥ 0 && Distributions.location(d.untruncated) == 0
end
_half_cauchy_scale(d::Distributions.Truncated) = Distributions.scale(d.untruncated)

"""
    simulate_logistic(n, p[, γ0, Z_idx_list])

Simulate data from a Bayesian logistic regression model with optional random effects.

# Arguments
- `n`: number of observations
- `p`: number of fixed-effect predictors (including intercept column)
- `γ0`: optional binary vector of length `p` indicating active predictors
- `Z_idx_list`: optional `Vector{Vector{Int}}` of group membership indices for random effects

# Returns
`(y, X, β, γ, β_r, Z_σ)` — response, design matrix, fixed effects, inclusion indicators,
random effects (vector of vectors), and random effect standard deviations.
"""
function simulate_logistic(n, p, γ0 = nothing, Z_idx_list::Union{Nothing, Vector{Vector{Int}}} = nothing)

    X = randn(n, p - 1)
    X .-= StatsBase.mean(X, dims=1)
    X = [ones(n) X]

    # μ = randn()
    if isnothing(γ0)
        γ = ones(Int, p)#rand(0:1, p)
    else
        γ = γ0
    end
    β = γ .* randn(p)

    logits = X * β# muladd(X, β, μ)

    if !isnothing(Z_idx_list)

        Z_no_params = map(length ∘ unique, Z_idx_list)
        pᵣ = length(Z_no_params)
        β_r = Vector{Vector{Float64}}(undef, pᵣ)

        # Z_μ = rand(Normal(0, 10), pᵣ)
        Z_σ = rand(truncated(Normal(0, 3), 0, Inf), pᵣ)
        for j in eachindex(β_r)
            β_r[j] = rand(Normal(0, Z_σ[j]), Z_no_params[j])
            # β_r[j] = rand(Normal(Z_μ[j], Z_σ[j]), Z_no_params[j])
            # β_r[j] ~ filldist(Normal(), Z_no_params[j])
        end

        for (j, idxs) in enumerate(Z_idx_list)
            logits .+= β_r[j][idxs]
        end
    else
        β_r = Vector{Vector{Float64}}()
        Z_σ = Float64[]
    end

    y = Vector{Int}(undef, n)
    for i in eachindex(y, logits)
        y[i] = rand(Distributions.BernoulliLogit(logits[i]))
    end
    return y, X, β, γ, β_r, Z_σ
end

"""
    mysamplerPG(y, X, nsamples)

Pólya-Gamma Gibbs sampler for Bayesian logistic regression without random effects.
Returns an `nsamples × p` matrix of posterior samples for the fixed effects.
"""
function mysamplerPG(y, X, nsamples)
    n, p = size(X)
    β = zeros(p)
    samples = zeros(nsamples, p)

    κ      = y .- 0.5
    XTκ    = X' * κ

    prior_β_μ = FillArrays.Zeros(p)   # prior mean of β
    prior_β_Σ = I                     # prior covmat of β
    prior_β_Ω = inv(prior_β_Σ)        # prior precision of β
    prior_β_p = prior_β_Ω * prior_β_μ # prior potential vector of β

    ω      = Vector{Float64}(undef, n)
    logits = Vector{Float64}(undef, n)
    # m_ω    = Vector{Float64}(undef, p)
    # V_ω    = Matrix{Float64}(undef, p, p)

    β = rand(p)
    ProgressMeter.@showprogress for it in 1:nsamples

        mul!(logits, X, β)

        for i in eachindex(ω, logits)
            ω[i] = rand(PolyaGammaHybridSamplers.PolyaGammaHybridSampler(1, logits[i]))
        end

        Ω = Diagonal(ω)
        V_ω = inv(X' * Ω * X + prior_β_Ω)
        m_ω = V_ω * (XTκ + prior_β_p)
        Distributions.rand!(MvNormal(m_ω, Symmetric(V_ω)), β)

        samples[it, :] .= β
    end
    return samples
end

"""
    sample_logreg(y, X, Z_idx_list; no_samples, variable_selection, σ_r_prior)

Convenience wrapper around `mysamplerPG` that returns an `MCMCChains.Chains` object
with named parameters.

# Arguments
- `σ_r_prior`: prior on random effect standard deviations (positional so Julia specializes). Options:
  - `nothing` (default): `InverseGamma(0.001, 0.001)` on σ² (conjugate)
  - `InverseGamma(a, b)`: conjugate Gibbs update
  - `truncated(Cauchy(0, A), 0, Inf)`: Gelman (2006) auxiliary variable Gibbs
  - any other `UnivariateDistribution`: adaptive MH on log(σ)
  - `Product(...)`: per-group priors (length must match number of random effect groups)

# Keyword Arguments
- `no_samples::Int = 50_000`: number of posterior samples
- `variable_selection::Bool = false`: use spike-and-slab variable selection on fixed effects
- `use_augmented_likelihood::Bool = true`: if `true`, use the O(n) conditional-on-ω likelihood
  ratio for variable selection moves; if `false`, use the original O(n×ptot) full logistic
  likelihood (slower but useful for verifying the stationary distribution is unaffected)
"""
function sample_logreg(y, X, Z_idx_list::Vector{Vector{Int}},
        σ_r_prior::Union{Nothing, Distributions.UnivariateDistribution, Distributions.Product} = nothing;
        no_samples = 50_000, variable_selection::Bool = false, use_augmented_likelihood::Bool = true,
        verbose::Bool = true, rng = Random.default_rng())

    Z_no_params = map(length ∘ unique, Z_idx_list)
    start_time_pg = time()
    samples_self_PG_rf_vs = mysamplerPG(y, X, Z_idx_list, no_samples, variable_selection, σ_r_prior; use_augmented_likelihood, verbose, rng)
    stop_time_pg = time()
    param_names_random = Vector{String}(undef, sum(Z_no_params))
    for j in eachindex(Z_no_params)
        from_idx = sum(Z_no_params[1:j-1]) + 1
        for k in 1:Z_no_params[j]
            param_names_random[from_idx + k - 1] = "β_r[$(j)][$(k)]"
        end
    end
    param_names = [
        ["β[$i]" for i in axes(X, 2)];
        param_names_random;
        [ "σ[$(j)]" for j in 1:length(Z_no_params) ]
    ]
    return MCMCChains.Chains(samples_self_PG_rf_vs, param_names, info = (; start_time = start_time_pg, stop_time = stop_time_pg))
end


"""
    mysamplerPG(y, X, Z_idx_list, nsamples[, variable_selection]; σ_r_prior)

Pólya-Gamma Gibbs sampler for Bayesian logistic regression with random effects.

Uses block Gibbs sampling with a two-level Schur complement to invert the
joint precision matrix efficiently. The dominant cost is O(p³) for the
fixed-effects block, independent of the number of random effect levels.

# Arguments
- `y`: binary response vector (length `n`)
- `X`: fixed-effect design matrix (`n × p`)
- `Z_idx_list`: `Vector{Vector{Int}}` of group membership indices for random effects
- `nsamples`: number of MCMC iterations
- `variable_selection`: if `true`, use spike-and-slab priors on fixed effects
  (intercept always included). Default `false`.
- `σ_r_prior`: prior on random effect SDs (see `sample_logreg` for details). Default `nothing`.

# Keyword Arguments
- `use_augmented_likelihood::Bool = true`: if `true`, use the O(n) conditional-on-ω likelihood
  ratio for variable selection; if `false`, use the original full logistic likelihood.

# Returns
An `nsamples × (ptot + pᵣ)` matrix where columns are
`[β_fixed; β_random; σ_1, ..., σ_pᵣ]`.
"""
function mysamplerPG(y, X, Z_idx_list::Vector{Vector{Int}}, nsamples,
        variable_selection::Bool = false,
        σ_r_prior::Union{Nothing, Distributions.UnivariateDistribution, Distributions.Product} = nothing;
        use_augmented_likelihood::Bool = true,
        verbose::Bool = true, rng = Random.default_rng())

    n, p = size(X)

    Z_no_params = map(length ∘ unique, Z_idx_list)
    pᵣ = length(Z_no_params)
    ptot = p + sum(Z_no_params)
    β = zeros(ptot)
    samples = zeros(nsamples, ptot + pᵣ) # no. β + no. σ_z

    β_f = view(β, 1:p)
    β_r = view(β, p+1:ptot)

    κ      = y .- 0.5
    XTκ    = X' * κ

    prior_β_μ = FillArrays.Zeros(p)   # prior mean of β
    prior_β_Σ = I                     # prior covmat of β
    prior_β_Ω = inv(prior_β_Σ)        # prior precision of β
    prior_β_p = prior_β_Ω * prior_β_μ # prior potential vector of β

    # set up σ_r prior distributions per random effect group
    σ_r_priors = if isnothing(σ_r_prior)
        # default: InverseGamma(0.001, 0.001) on σ² (conjugate)
        fill(InverseGamma(0.001, 0.001), pᵣ)
    elseif σ_r_prior isa Distributions.Product
        @assert length(σ_r_prior) == pᵣ "σ_r_prior must have length pᵣ = $pᵣ"
        collect(σ_r_prior.v)
    else
        fill(σ_r_prior, pᵣ)
    end
    σ_r_conjugate = all(d -> d isa InverseGamma, σ_r_priors)

    # for conjugate case, extract shape and scale
    a₀ = [d isa InverseGamma ? shape(d) : NaN for d in σ_r_priors]
    b₀ = [d isa InverseGamma ? scale(d) : NaN for d in σ_r_priors]

    # for half-Cauchy case, Gelman (2006) auxiliary variable Gibbs sampler
    # σ² | λ ~ IG(1/2, 1/λ), λ ~ IG(1/2, 1/A²) implies σ ~ half-Cauchy(0, A)
    σ_r_is_half_cauchy = [_is_half_cauchy(d) for d in σ_r_priors]
    σ_r_cauchy_A² = [σ_r_is_half_cauchy[i] ? _half_cauchy_scale(σ_r_priors[i])^2 : NaN for i in eachindex(σ_r_priors)]
    λ_aux = ones(pᵣ) # auxiliary variable for half-Cauchy Gibbs sampler

    # for non-conjugate case, adaptive MH on log(σ)
    σ_r_log_proposal_sd = ones(pᵣ)  # proposal sd on log-scale
    σ_r_accepted = zeros(Int, pᵣ)
    σ_r_total    = zeros(Int, pᵣ)

    prior_β_p2 = FillArrays.Zeros(p + sum(Z_no_params))

    ω      = Vector{Float64}(undef, n)
    logits = Vector{Float64}(undef, n)
    Ω      = Diagonal(ω)

    Z = zeros(n, sum(Z_no_params))
    for i in 1:pᵣ
        idxs = Z_idx_list[i]
        from = sum(Z_no_params[1:i-1])
        for j in eachindex(idxs)
            Z[j, from + idxs[j]] = 1.0
        end
    end
    Z_idx = map(1:length(Z_no_params)) do i
        from = 1 + sum(Z_no_params[1:i-1])
        to = from + Z_no_params[i] - 1
        from:to
    end
    iZ1 = 1:Z_no_params[1]
    iZ2 = Z_no_params[1]+1:sum(Z_no_params)
    Z1 = Z[:, iZ1]
    Z2 = Z[:, iZ2]

    XZ = [X Z]
    XZTκ    = XZ' * κ

    Zs = SparseArrays.sparse(Z)
    Zs_temp = copy(Zs)

    Random.randn!(rng, β)
    uhelper_ptot = similar(β, ptot)
    uhelper_n = similar(β, n)

    σ_z = abs.(randn(rng, pᵣ)) .+ 0.1
    σ_z_vec = Vector{Float64}(undef, sum(Z_no_params))


    proposal_sd = ones(p)
    log_slab_prior_func = (b) -> logpdf(Normal(), b)

    # Pre-compute XZ' κ (used in conditional log-likelihood ratio given ω)
    XZTκ_col = XZ' * κ  # ptot-length vector
    # The weighted column norms XZ[:,i]' Ω XZ[:,i] are recomputed each iteration
    # after ω is sampled (stored in xz_omega_diag)
    xz_omega_diag = Vector{Float64}(undef, p)

    # O(n) log-likelihood ratio for changing β[i] from b_old to b_new,
    # conditional on the Pólya-Gamma augmentation variables ω.
    # Uses: Δℓ = (b_new - b_old) * XZ[:,i]'κ
    #         - 0.5*(b_new² - b_old²) * XZ[:,i]'Ω XZ[:,i]
    #         + (b_new - b_old) * Σ_{j≠i} β[j] * XZ[:,i]'Ω XZ[:,j]  -- but this
    #   simplifies because we can write the full conditional quadratic form.
    # Actually the augmented likelihood is:
    #   ℓ(β|ω) = κ'XZ β - 0.5 β'XZ'Ω XZ β
    # So Δℓ = (b_new - b_old) * [XZ'κ]_i
    #       - 0.5*(b_new² - b_old²) * [XZ'Ω XZ]_{ii}
    #       - (b_new - b_old) * Σ_{j≠i} β[j] * [XZ'Ω XZ]_{ij}
    # We can compute the last term as (b_new - b_old) * ([XZ'Ω logits]_i - b_old * [XZ'Ω XZ]_{ii})
    # where logits = XZ β. This avoids forming the full XZ'Ω XZ matrix.
    log_likelihood_ratio_func_augmented = (b_new, b_old, i) -> begin
        Δb = b_new - b_old
        # XZ[:,i]' Ω logits  where logits = XZ * β (with b_old at position i)
        xz_omega_logits_i = zero(Float64)
        @inbounds for k in eachindex(ω, logits)
            xz_omega_logits_i += XZ[k, i] * ω[k] * logits[k]
        end
        # logits currently has b_old at position i, so:
        # XZ[:,i]'Ω (XZ β) = xz_omega_logits_i
        # The cross term Σ_j β[j] * [XZ'Ω XZ]_{ij} = XZ[:,i]'Ω logits
        return Δb * XZTκ_col[i] - 0.5 * (b_new^2 - b_old^2) * xz_omega_diag[i] -
               Δb * (xz_omega_logits_i - b_old * xz_omega_diag[i])
    end

    # Original O(n × ptot) log-likelihood ratio using the full logistic likelihood
    yXZ = y' * XZ
    b_temp = similar(β)
    log_likelihood_ratio_func_original = (b_new, b_old, i) -> begin
        copyto!(b_temp, β)
        b_temp[i] = b_old
        loglik_curr = manual_loglik_for_pg_vs(b_temp, yXZ, XZ, logits)
        copyto!(b_temp, β)
        b_temp[i] = b_new
        loglik_prop = manual_loglik_for_pg_vs(b_temp, yXZ, XZ, logits)
        return loglik_prop - loglik_curr
    end

    log_likelihood_ratio_func = use_augmented_likelihood ? log_likelihood_ratio_func_augmented : log_likelihood_ratio_func_original

    prior_β_Ω2 = [
        prior_β_Ω               zeros(p, sum(Z_no_params));
        zeros(sum(Z_no_params), p)   Diagonal(1 ./ σ_z_vec .^2)
    ]

    Z_idx_ranges = [
        Vector{Vector{Int64}}()
        for _ in 1:length(Z_no_params)
    ]
    for j in 1:length(Z_no_params)
        for i in 1:Z_no_params[j]
            push!(Z_idx_ranges[j], findall(==(i), Z_idx_list[j]))
        end
    end
    Z_idx_intersect = Matrix{Vector{Int}}(undef, length(Z_idx_ranges[1]), length(Z_idx_ranges[2]))
    fill_intersect_sorted!(Z_idx_intersect, Z_idx_ranges)

    A2_vec    = zeros(Float64, Z_no_params[1])
    invA2_vec = zeros(Float64, Z_no_params[1])
    A2    = Diagonal(A2_vec)
    invA2 = Diagonal(invA2_vec)
    B2 = zeros(Float64, Z_no_params[1], Z_no_params[2])
    D2_vec    = zeros(Float64, Z_no_params[2])
    invD2_vec = zeros(Float64, Z_no_params[2])
    D2    = Diagonal(D2_vec)
    invD2 = Diagonal(invD2_vec)

    A = similar(uhelper_ptot, p, p)
    B = similar(uhelper_ptot, p, ptot - p)

    # Pre-allocate matrices to avoid allocations in the loop
    inv_D2 = zeros(Float64, Z_no_params[2], Z_no_params[2])
    inv_Schur_comp_M2_D = zeros(Float64, Z_no_params[1], Z_no_params[1])
    inv_D = zeros(Float64, sum(Z_no_params), sum(Z_no_params))
    inv_M = zeros(Float64, ptot, ptot)
    Schur_comp_M2_D = zeros(Float64, Z_no_params[1], Z_no_params[1])
    Schur_comp_M_D = zeros(Float64, p, p)
    inv_Schur_comp_M_D = zeros(Float64, p, p)

    # Temporary matrices for intermediate calculations
    temp_B2_invD2 = zeros(Float64, Z_no_params[1], Z_no_params[2])
    temp_invD2_B2t = zeros(Float64, Z_no_params[2], Z_no_params[1])
    temp_B_invD = zeros(Float64, p, sum(Z_no_params))
    temp_invD_Bt = zeros(Float64, sum(Z_no_params), p)

    temp1a = zeros(Float64, Z_no_params[1], Z_no_params[2])
    temp1b = zeros(Float64, Z_no_params[1], Z_no_params[2])
    temp1c  = zeros(Float64, Z_no_params[2], Z_no_params[2])
    temp_inv_M_br = zeros(Float64, sum(Z_no_params), sum(Z_no_params))
    m_ωγ_full = similar(β)

    prog = ProgressMeter.Progress(nsamples; enabled = verbose)
    for it in 1:nsamples

        # Step 1: compute logits = X * β_f + Z * β_r
        mul!(logits, X, β_f)
        for (j, idxs) in enumerate(Z_idx_list)
            β_r_v = view(β_r, Z_idx[j])
            for (il, ir) in enumerate(idxs)
                logits[il] += β_r_v[ir]
            end
        end

        # Step 2: sample Pólya-Gamma augmentation variables ω_i ~ PG(1, logit_i)
        for i in eachindex(ω, logits)
            ω[i] = rand(rng, PolyaGammaHybridSamplers.PolyaGammaHybridSampler(1, logits[i]))
        end

        # Step 2b: compute weighted diagonal norms for variable selection (only needed for augmented likelihood)
        if variable_selection && use_augmented_likelihood
            @inbounds for i in 1:p
                s = zero(Float64)
                for k in eachindex(ω)
                    s += XZ[k, i]^2 * ω[k]
                end
                xz_omega_diag[i] = s
            end
        end

        # Step 3: update σ_z_vec and prior precision diagonal
        for i in 1:pᵣ
            from = 1 + sum(Z_no_params[1:i-1])
            to = from + Z_no_params[i] - 1
            for j in from:to
                σ_z_vec[j] = σ_z[i]
            end

            prec_z = 1 / abs2(σ_z[i])
            for j in p+from:p+to
                prior_β_Ω2[j, j] = prec_z
            end
        end

        # Step 4: Compute V_ω = inv(M) where M = [X Z]' Ω [X Z] + prior_β_Ω2
        # using a two-level Schur complement to avoid O(ptot³) inversion.
        #
        # Partition M = [A B; B' D] where:
        #   A = X' Ω X + prior_β_Ω     (p × p, fixed effects block)
        #   B = X' Ω Z                  (p × n_random, cross block)
        #   D = Z' Ω Z + diag(1/σ²)    (n_random × n_random, random effects block)
        #
        # Then inv(M) via Schur complement on D:
        #   S = A - B inv(D) B'
        #   inv(M) = [inv(S), -inv(S) B inv(D); -inv(D) B' inv(S), inv(D) + inv(D) B' inv(S) B inv(D)]
        #
        # D itself is block-structured as [A2 B2; B2' D2] (one block per random effect group),
        # so inv(D) is computed via a nested Schur complement — never forming the full D.
        # The dominant cost is O(p³) for inv(S), independent of the number of random effects.

        # A = X' Ω X + prior_β_Ω
        for j in 1:p
            for i in 1:j-1
                A[i, j] = @views(dot(X[:, i], Ω,  X[:, j]))
                A[j, i] = A[i, j]
            end
            A[j, j] = @views(dot(X[:, j], Ω,  X[:, j])) + prior_β_Ω[j, j]
        end

        # B = X' Ω Z  (using sparse Z for efficiency)
        fillB_1(B, Ω, X, Zs, Zs_temp)

        # Compute diagonal blocks of D: A2 = Z1' Ω Z1 + I/σ₁², D2 = Z2' Ω Z2 + I/σ₂², B2 = Z1' Ω Z2
        for i in 1:Z_no_params[1]
            A2_vec[i] = sum(@view(ω[Z_idx_ranges[1][i]])) + 1 / σ_z[1]^2
            invA2_vec[i] = inv(A2_vec[i])
        end

        for j in 1:Z_no_params[2]
            for i in 1:Z_no_params[1]
                B2[i, j] = sum(@view(ω[Z_idx_intersect[i, j]]))
            end
        end

        for i in 1:Z_no_params[2]
            D2_vec[i] = sum(@view(ω[Z_idx_ranges[2][i]])) + 1 / σ_z[2]^2
            invD2_vec[i] = inv(D2_vec[i])
        end

        # Compute inv(D) via inner Schur complement:
        # inv(A2 - B2 inv(D2) B2') using Woodbury identity:
        #   = inv(A2) + inv(A2) B2 inv(D2 - B2' inv(A2) B2) B2' inv(A2)
        mul!(temp1a, invA2, B2)
        copyto!(temp1c, D2)
        mul!(temp1c, B2', temp1a, -1.0, 1.0)
        # temp1c ≈ D2 - B2' * inv(A2) * B2
        inv_temp2 = inv(Symmetric(temp1c)) # inevitable allocation here
        mul!(temp1b, temp1a, inv_temp2)
        copyto!(inv_Schur_comp_M2_D, invA2)
        mul!(inv_Schur_comp_M2_D, temp1b, temp1a', 1.0, 1.0)
        # until here it's definitely correct
        # inv_Schur_comp_M2_D ≈ inv(A2 - B2 * inv(D2) * B2')
        # inv_Schur_comp_M2_D ≈ inv(A2) + inv(A2) * B2 * inv(D2 - B2' * inv(A2) * B2) * B2' * inv(A2) # this expansion is computed efficiently above



        # Build inv_D block matrix manually to avoid allocation
        # Top-left block: inv(Schur_comp_M2_D)
        inv_D[1:Z_no_params[1], 1:Z_no_params[1]] .= inv_Schur_comp_M2_D

        # Top-right block: -inv(Schur_comp_M2_D) * B2 * inv(D2)
        mul!(temp_B2_invD2, inv_Schur_comp_M2_D, B2)
        mul!(view(inv_D, 1:Z_no_params[1], Z_no_params[1]+1:sum(Z_no_params)), temp_B2_invD2, invD2)
        inv_D[1:Z_no_params[1], Z_no_params[1]+1:sum(Z_no_params)] .*= -1

        # Bottom-left block: -inv(D2) * B2' * inv(Schur_comp_M2_D)
        mul!(temp_invD2_B2t, invD2, B2')
        mul!(view(inv_D, Z_no_params[1]+1:sum(Z_no_params), 1:Z_no_params[1]), temp_invD2_B2t, inv_Schur_comp_M2_D)
        inv_D[Z_no_params[1]+1:sum(Z_no_params), 1:Z_no_params[1]] .*= -1

        # Bottom-right block: inv(D2) + inv(D2) * B2' * inv(Schur_comp_M2_D) * B2 * inv(D2)
        mul!(temp_B2_invD2, inv_Schur_comp_M2_D, B2)
        mul!(temp1c, temp_invD2_B2t, temp_B2_invD2)
        mul!(view(inv_D, Z_no_params[1]+1:sum(Z_no_params), Z_no_params[1]+1:sum(Z_no_params)), temp1c, invD2)
        inv_D[Z_no_params[1]+1:sum(Z_no_params), Z_no_params[1]+1:sum(Z_no_params)] .+= invD2

        # Outer Schur complement: S = A - B inv(D) B'
        mul!(temp_B_invD, B, inv_D)
        mul!(Schur_comp_M_D, temp_B_invD, B')
        Schur_comp_M_D .= A .- Schur_comp_M_D

        # inv(S) is O(p³) — does not scale with number of random effects
        copyto!(inv_Schur_comp_M_D, Schur_comp_M_D)
        inv_Schur_comp_M_D .= inv(inv_Schur_comp_M_D)

        # Assemble inv_M = inv([A B; B' D]) block-by-block
        # Top-left: inv(S)
        inv_M[1:p, 1:p] .= inv_Schur_comp_M_D

        # Top-right: -inv(S) B inv(D)
        mul!(temp_B_invD, inv_Schur_comp_M_D, B)
        mul!(view(inv_M, 1:p, p+1:ptot), temp_B_invD, inv_D)
        inv_M[1:p, p+1:ptot] .*= -1

        # Bottom-left: -inv(D) B' inv(S)
        mul!(temp_invD_Bt, inv_D, B')
        mul!(view(inv_M, p+1:ptot, 1:p), temp_invD_Bt, inv_Schur_comp_M_D)
        inv_M[p+1:ptot, 1:p] .*= -1

        # Bottom-right: inv(D) + inv(D) B' inv(S) B inv(D)
        mul!(temp_B_invD, inv_Schur_comp_M_D, B)
        mul!(temp_inv_M_br, temp_invD_Bt, temp_B_invD)
        mul!(view(inv_M, p+1:ptot, p+1:ptot), temp_inv_M_br, inv_D)
        inv_M[p+1:ptot, p+1:ptot] .+= inv_D
        # inv_M ≈ V_ω = inv([X Z]' Ω [X Z] + prior_β_Ω2)

        # Step 5: sample β (and γ if variable selection)
        if !variable_selection

            # Allocation-free sampling from N(m_ω, V_ω) using the identity:
            #   β = V_ω * (XZ' sqrt(Ω) u + sqrt(prior_β_Ω2) v + XZTκ + prior_β_p2)
            # where u ~ N(0, I_n), v ~ N(0, I_ptot)
            Random.randn!(rng, uhelper_n)
            lmul!(sqrt(Ω), uhelper_n)
            mul!(uhelper_ptot, XZ', uhelper_n)
            for i in eachindex(uhelper_ptot)
                uhelper_ptot[i] += sqrt(prior_β_Ω2[i, i]) * randn(rng)
            end
            uhelper_ptot .+= XZTκ .+ prior_β_p2
            mul!(β, inv_M, uhelper_ptot)

        else

            # Variable selection: sample from the conditional N(m_ω|γ, V_ω|γ)
            # where we condition on the zero entries of β being exactly zero.
            V_ω = inv_M
            m_ω = V_ω * (XZTκ + prior_β_p2)

            γ = .!iszero.(β)
            i11 = γ
            i22 = .!γ
            V_ω11 = view(V_ω, i11, i11)
            V_ω22 = view(V_ω, i22, i22)
            V_ω12 = view(V_ω, i11, i22)

            tmp = V_ω12 * inv(V_ω22)
            V_ωγ = V_ω11 - tmp * V_ω12'

            m_ωγ = view(m_ωγ_full, 1:sum(i11))
            copyto!(m_ωγ, @view(m_ω[i11]))
            mul!(m_ωγ, tmp, @view(m_ω[i22]), -1.0, 1.0)

            Distributions.rand!(rng, MvNormal(m_ωγ, Symmetric(V_ωγ)), view(β, i11))

            # Recompute logits before variable selection moves so log_likelihood_ratio_func
            # sees the current β values (logits was overwritten by Step 1 with the *previous* β).
            mul!(logits, XZ, β)

            for i in 2:length(β_f)

                if iszero(β_f[i])

                    proposal = randn(rng) * proposal_sd[i]
                    log_like_ratio = log_likelihood_ratio_func(proposal, 0, i)

                    log_prior_ratio    = log_slab_prior_func(β_f[i]) - 0
                    log_proposal_ratio = 0                         - logpdf(Normal(0, proposal_sd[i]), β_f[i])

                    log_alpha_gamma_flip = log_like_ratio + log_prior_ratio + log_proposal_ratio
                    alpha_gamma_flip = exp(log_alpha_gamma_flip)

                    if rand(rng) < alpha_gamma_flip
                        β_f[i] = proposal
                        if use_augmented_likelihood
                            # update logits incrementally: logits += proposal * XZ[:,i]
                            @inbounds for k in eachindex(logits)
                                logits[k] += proposal * XZ[k, i]
                            end
                        end
                    end

                else
                    log_like_ratio = log_likelihood_ratio_func(0, β_f[i], i)

                    log_prior_ratio    = 0                                       - log_slab_prior_func(β_f[i])
                    log_proposal_ratio = logpdf(Normal(0, proposal_sd[i]), β_f[i]) - 0

                    log_alpha_gamma_flip = log_like_ratio + log_prior_ratio + log_proposal_ratio

                    alpha_gamma_flip = exp(log_alpha_gamma_flip)

                    if rand(rng) < alpha_gamma_flip
                        if use_augmented_likelihood
                            # update logits incrementally: logits -= old_β * XZ[:,i]
                            old_val = β_f[i]
                            @inbounds for k in eachindex(logits)
                                logits[k] -= old_val * XZ[k, i]
                            end
                        end
                        β_f[i] = zero(eltype(β))
                    end
                end
            end
        end

        # Step 6: sample the random effect standard deviations σ_z
        for i in 1:pᵣ
            β_r_i = view(β_r, Z_idx[i])
            n_r_i = Z_no_params[i]
            ss_i  = sum(abs2, β_r_i)

            if σ_r_priors[i] isa InverseGamma
                # conjugate update: InverseGamma prior on σ²
                aₙ = a₀[i] + n_r_i / 2
                bₙ = b₀[i] + ss_i / 2
                D_σ² = InverseGamma(aₙ, bₙ)
                σ_z[i] = sqrt(rand(rng, D_σ²))
            elseif σ_r_is_half_cauchy[i]
                # Gelman (2006) auxiliary variable Gibbs sampler for half-Cauchy(0, A)
                # σ² | β_r, λ ~ IG(n_r/2 + 1/2, ss/2 + 1/λ)
                σ_z[i] = sqrt(rand(rng, InverseGamma(n_r_i / 2 + 0.5, ss_i / 2 + 1 / λ_aux[i])))
                # λ | σ² ~ IG(1, 1/σ² + 1/A²)
                λ_aux[i] = rand(rng, InverseGamma(1.0, 1 / σ_z[i]^2 + 1 / σ_r_cauchy_A²[i]))
            else
                # adaptive Metropolis-Hastings on log(σ)
                log_σ_curr = log(σ_z[i])
                log_σ_prop = log_σ_curr + σ_r_log_proposal_sd[i] * randn(rng)
                σ_prop = exp(log_σ_prop)

                # log full conditional: log p(β_r | σ) + log p(σ) + log-Jacobian
                # log p(β_r | σ) = -n_r * log(σ) - ss / (2σ²)
                log_fc_curr = -n_r_i * log_σ_curr - ss_i / (2 * abs2(σ_z[i])) + logpdf(σ_r_priors[i], σ_z[i]) + log_σ_curr
                log_fc_prop = -n_r_i * log_σ_prop - ss_i / (2 * abs2(σ_prop))  + logpdf(σ_r_priors[i], σ_prop) + log_σ_prop

                if log(rand(rng)) < log_fc_prop - log_fc_curr
                    σ_z[i] = σ_prop
                    σ_r_accepted[i] += 1
                end
                σ_r_total[i] += 1

                # Robbins-Monro adaptation of log-proposal sd
                if σ_r_total[i] <= nsamples ÷ 2
                    δ = 1 / sqrt(σ_r_total[i])
                    accept_rate = σ_r_accepted[i] / σ_r_total[i]
                    σ_r_log_proposal_sd[i] = exp(log(σ_r_log_proposal_sd[i]) + δ * (accept_rate - 0.44))
                end
            end
        end


        samples[it, eachindex(β)] .= β
        samples[it, length(β) + 1:end] .= σ_z
        ProgressMeter.next!(prog)
    end
    return samples
end

"""Log-likelihood of the logistic regression model, using LoopVectorization for speed."""
function manual_loglik_for_pg_vs(β, yX, X, logits)

    # @show size(β), size(X), size(yX), size(logits)
    mul!(logits, X, β)
    # logits = X * β
    loglikelihood = dot(yX, β)

    LoopVectorization.@turbo for i in eachindex(logits)
        # 33.23111882352963 is from LogExpFunctions.log1pexp (we don't care about the other branches)
        loglikelihood -= ifelse(logits[i] > 33.23111882352963, logits[i], log(1 + exp(logits[i]))) # log1p is pretty slow
    end

    # logprior = sum(βᵢ -> logpdf(Normal(), βᵢ), β)
    return loglikelihood# + logprior
end

"""
    mysamplerPG_vs(y, X, nsamples)

Pólya-Gamma sampler with spike-and-slab variable selection, without random effects.
Returns an `nsamples × p` matrix of posterior samples.
"""
function mysamplerPG_vs(y, X, nsamples)
    n, p = size(X)
    β = zeros(p)
    samples = zeros(nsamples, p)

    κ      = y .- 0.5
    XTκ    = X' * κ

    prior_β_μ = FillArrays.Zeros(p)   # prior mean of β
    prior_β_Σ = I                     # prior covmat of β
    prior_β_Ω = inv(prior_β_Σ)        # prior precision of β
    prior_β_p = prior_β_Ω * prior_β_μ # prior potential vector of β

    ω      = Vector{Float64}(undef, n)
    logits = Vector{Float64}(undef, n)
    # m_ω    = Vector{Float64}(undef, p)
    # V_ω    = Matrix{Float64}(undef, p, p)

    proposal_sd = ones(p)
    log_slab_prior_func = (b) -> logpdf(Normal(), b)

    yX = y' * X
    b_temp = similar(β)
    log_likelihood_ratio_func = (b_new, b_old, i) -> begin
        copyto!(b_temp, β)
        b_temp[i] = b_old
        loglik_curr = manual_loglik_for_pg_vs(b_temp, yX, X, logits)
        copyto!(b_temp, β)
        b_temp[i] = b_new
        loglik_prop = manual_loglik_for_pg_vs(b_temp, yX, X, logits)
        return loglik_prop - loglik_curr
    end
    # log_likelihood_ratio_func(0.5, 0.0, 2) # test

    β = rand(p)
    ProgressMeter.@showprogress for it in 1:nsamples

        # between model move
        # sample γ
        for i in 2:length(β)

            # TODO 1. instead of doing Robbins-Monroe, we can base proposal_sd on the conditional variance?
            # TODO 2. instead of evaluating the full likelihood, can we evaluate the conditional | ω?

            if iszero(β[i])

                proposal = randn() * proposal_sd[i]
                log_like_ratio = log_likelihood_ratio_func(proposal, 0, i)

                log_prior_ratio    = log_slab_prior_func(β[i]) - 0
                log_proposal_ratio = 0                         - logpdf(Normal(0, proposal_sd[i]), β[i])

                log_alpha_gamma_flip = log_like_ratio + log_prior_ratio + log_proposal_ratio
                alpha_gamma_flip = exp(log_alpha_gamma_flip)

                if rand() < alpha_gamma_flip
                    β[i] = proposal
                end

            else
                log_like_ratio = log_likelihood_ratio_func(0, β[i], i)

                log_prior_ratio    = 0                                       - log_slab_prior_func(β[i])
                log_proposal_ratio = logpdf(Normal(0, proposal_sd[i]), β[i]) - 0

                log_alpha_gamma_flip = log_like_ratio + log_prior_ratio + log_proposal_ratio

                alpha_gamma_flip = exp(log_alpha_gamma_flip)

                if rand() < alpha_gamma_flip
                    β[i] = zero(eltype(β))
                end
            end
        end

        # within model move
        mul!(logits, X, β)
        for i in eachindex(ω, logits)
            ω[i] = rand(PolyaGammaHybridSamplers.PolyaGammaHybridSampler(1, logits[i]))
        end
        Ω = Diagonal(ω)
        V_ω = inv(X' * Ω * X + prior_β_Ω)
        m_ω = V_ω * (XTκ + prior_β_p)

        # TODO: need to sample from the conditional given the zeros in β!
        γ = .!iszero.(β)
        i11 = γ
        i22 = .!γ
        V_ω11 = view(V_ω, i11, i11)
        V_ω22 = view(V_ω, i22, i22)
        V_ω12 = view(V_ω, i11, i22)

        tmp = V_ω12 * inv(V_ω22)
        V_ωγ = V_ω11 - tmp * V_ω12'
        # m_ωγ[i11] + tmp * (0 - m_ω[i22])
        m_ωγ = m_ω[i11] - tmp * m_ω[i22]

        Distributions.rand!(MvNormal(m_ωγ, Symmetric(V_ωγ)), view(β, i11))

        samples[it, :] .= β
    end
    return samples
end


function fillB_0(B, Ω, X, Z)
    for j in axes(B, 2)
        for i in axes(B, 1)
            B[i, j] = @views(dot(X[:, i], Ω,  Z[:, j]))
        end
    end
end
function fillB_1(B, Ω, X, Zs, ΩZs)
    # p = size(X, 2)
    # ptot = p + sum(Z_no_params)
    # B = similar(uhelper_ptot, p, ptot - p)
    # Ω = Diagonal(randn(size(X, 1)))
    # Zs = SparseArrays.sparse(Z)
    # Zs_temp = copy(Zs)
    # mul!(Zs_temp, Ω, Zs)
    # Zs_temp ≈ Ω * Zs
    # b0 = @benchmark fillB_0($B, $Ω, $X, $Z)
    # b1 = @benchmark fillB_1($B, $Ω, $X, $Zs, $Zs_temp)
    # judge(median(b1), median(b0))

    mul!(ΩZs, Ω, Zs)
    mul!(B, X', ΩZs)
end



function sorted_intersect(a::Vector{T}, b::Vector{T}) where T
    len_a = length(a)
    len_b = length(b)
    result = Vector{T}()

    i, j = 1, 1
    while i <= len_a && j <= len_b
        val_a = a[i]
        val_b = b[j]

        if val_a < val_b
            i += 1
        elseif val_a > val_b
            j += 1
        else # val_a == val_b
            push!(result, val_a)
            i += 1
            j += 1
        end
    end
    return result
end
function fill_intersect_sorted!(Z_idx_intersect, Z_idx_ranges)
    A = Z_idx_ranges[1]
    B = Z_idx_ranges[2]
    for j in eachindex(B)
        for i in eachindex(A)
            # Use the custom, fast intersection
            Z_idx_intersect[i, j] = sorted_intersect(A[i], B[j])
        end
    end
    return Z_idx_intersect
end
function fill_intersect_naive!(Z_idx_intersect, Z_idx_ranges)
    A = Z_idx_ranges[1]
    B = Z_idx_ranges[2]
    for j in eachindex(B)
        for i in eachindex(A)
            # Use the custom, fast intersection
            Z_idx_intersect[i, j] = intersect(A[i], B[j])
        end
    end
    return Z_idx_intersect
end