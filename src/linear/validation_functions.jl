import CairoMakie
import CSV
import DataFrames as DF
import Dates
import JLD2
import Random
import Statistics

function linear_validation_settings(mode::AbstractString)
    if mode == "quick"
        return (
            mode = mode,
            benchmark_n_samples = 30_000,
            benchmark_n_warmup = 5_000,
            full_conditional_draws = 25_000,
            full_conditional_prob_step = 0.02,
            max_abs_incl_prob_error_threshold = 0.08,
            cor_bma_beta_threshold = 0.98,
            full_conditional_qq_correlation_threshold = 0.995,
        )
    elseif mode == "full"
        return (
            mode = mode,
            benchmark_n_samples = 150_000,
            benchmark_n_warmup = 20_000,
            full_conditional_draws = 75_000,
            full_conditional_prob_step = 0.01,
            max_abs_incl_prob_error_threshold = 0.05,
            cor_bma_beta_threshold = 0.995,
            full_conditional_qq_correlation_threshold = 0.998,
        )
    end

    throw(ArgumentError("Unsupported validation mode: $(mode). Expected quick or full."))
end

function linear_validation_paths(supplement_root::AbstractString, mode::AbstractString, seed::Integer)
    artifact_root = joinpath(supplement_root, "validation", "artifacts", "linear", "$(mode)_seed$(seed)")
    return (
        artifact_root = artifact_root,
        benchmark_cache = joinpath(artifact_root, "benchmark_cache.jld2"),
        metadata = joinpath(artifact_root, "metadata.csv"),
        status = joinpath(artifact_root, "status.csv"),
        predictor_comparison = joinpath(artifact_root, "predictor_comparison.csv"),
        bas_agreement_metrics = joinpath(artifact_root, "bas_agreement_metrics.csv"),
        full_conditional_metrics = joinpath(artifact_root, "full_conditional_metrics.csv"),
        agreement_figure = joinpath(artifact_root, "linear_bas_agreement.png"),
        full_conditional_figure = joinpath(artifact_root, "linear_full_conditionals.png"),
    )
end

function _load_or_run_linear_benchmark(settings, paths; force::Bool = false, seed::Integer = 2026)
    if !force && isfile(paths.benchmark_cache)
        cache = JLD2.load(paths.benchmark_cache)
        return (
            y = cache["y"],
            X = cache["X"],
            colnames = cache["colnames"],
            fit_bas = cache["fit_bas"],
            fit_moms = cache["fit_moms"],
            fit_rjmcmc = cache["fit_rjmcmc"],
            timings = cache["timings"],
        )
    end

    Random.seed!(seed)
    y, X, colnames = load_running_example()

    time_bas = @elapsed fit_bas = bas_lm2(y, X)

    moms_sampler = MOMS2(BetaAdaptiveRWNormalProposal(size(X, 2), settings.benchmark_n_warmup ÷ 2, settings.benchmark_n_warmup ÷ 2))
    time_moms = @elapsed fit_moms = mysampler(
        (X = X, y = y),
        moms_sampler;
        niter = settings.benchmark_n_samples,
        nburn = settings.benchmark_n_warmup,
        skip_within_move = false,
        within_move_from_fc = true,
        within_move_from_fc_during_warmup = false,
    )

    rjmcmc_sampler = MOMS2(BetaForsterProposal(y, X))
    time_rjmcmc = @elapsed fit_rjmcmc = mysampler(
        (X = X, y = y),
        rjmcmc_sampler;
        niter = settings.benchmark_n_samples,
        nburn = settings.benchmark_n_warmup,
        skip_within_move = false,
        within_move_from_fc = true,
    )

    timings = (bas = time_bas, moms = time_moms, rjmcmc = time_rjmcmc)
    JLD2.jldsave(
        paths.benchmark_cache,
        true;
        y = y,
        X = X,
        colnames = colnames,
        fit_bas = fit_bas,
        fit_moms = fit_moms,
        fit_rjmcmc = fit_rjmcmc,
        timings = timings,
    )

    return (
        y = y,
        X = X,
        colnames = colnames,
        fit_bas = fit_bas,
        fit_moms = fit_moms,
        fit_rjmcmc = fit_rjmcmc,
        timings = timings,
    )
end

function _linear_predictor_comparison(results)
    exact_beta = Vector{Float64}(results.fit_bas.β_BAS_R[4:end])
    exact_gamma = Vector{Float64}(results.fit_bas.incl_probs_BAS_R)
    moms_beta = Vector{Float64}(results.fit_moms.estimates.beta)
    moms_gamma = Vector{Float64}(results.fit_moms.incl_probs)
    rjmcmc_beta = Vector{Float64}(results.fit_rjmcmc.estimates.beta)
    rjmcmc_gamma = Vector{Float64}(results.fit_rjmcmc.incl_probs)

    return DF.DataFrame(
        predictor = String.(results.colnames),
        exact_incl_prob = exact_gamma,
        moms_incl_prob = moms_gamma,
        rjmcmc_incl_prob = rjmcmc_gamma,
        exact_beta = exact_beta,
        moms_beta = moms_beta,
        rjmcmc_beta = rjmcmc_beta,
        abs_incl_prob_error_moms = abs.(moms_gamma .- exact_gamma),
        abs_incl_prob_error_rjmcmc = abs.(rjmcmc_gamma .- exact_gamma),
        abs_beta_error_moms = abs.(moms_beta .- exact_beta),
        abs_beta_error_rjmcmc = abs.(rjmcmc_beta .- exact_beta),
    )
end

function _agreement_metrics_table(predictor_df::DF.DataFrame, settings)
    rows = DF.DataFrame(
        sampler = String[],
        metric = String[],
        comparison = String[],
        value = Float64[],
        threshold = Float64[],
        pass = Bool[],
    )

    sampler_defs = (
        ("MoMS", predictor_df.abs_incl_prob_error_moms, predictor_df.abs_beta_error_moms, predictor_df.exact_beta, predictor_df.moms_beta),
        ("RJMCMC", predictor_df.abs_incl_prob_error_rjmcmc, predictor_df.abs_beta_error_rjmcmc, predictor_df.exact_beta, predictor_df.rjmcmc_beta),
    )

    for (sampler_name, incl_errors, beta_errors, exact_beta, estimate_beta) in sampler_defs
        max_incl_error = maximum(incl_errors)
        beta_cor = Statistics.cor(exact_beta, estimate_beta)

        push!(rows, (; sampler = sampler_name, metric = "max_abs_incl_prob_error", comparison = "<=", value = max_incl_error, threshold = settings.max_abs_incl_prob_error_threshold, pass = max_incl_error <= settings.max_abs_incl_prob_error_threshold))
        push!(rows, (; sampler = sampler_name, metric = "cor_bma_beta", comparison = ">=", value = beta_cor, threshold = settings.cor_bma_beta_threshold, pass = beta_cor >= settings.cor_bma_beta_threshold))
    end

    return rows
end

function _median_probability_model(incl_probs::AbstractVector{<:Real})
    gamma = Int.(incl_probs .>= 0.5)
    if all(iszero, gamma)
        gamma[argmax(incl_probs)] = 1
    end
    return gamma
end

function _build_full_conditional_fixture(seed::Integer)
    Random.seed!(seed + 1)

    n = 25
    p = 12
    mu = 7.23
    sigma2 = 10.0
    g = 10.0

    X = randn(n, p)
    X .-= Statistics.mean(X, dims = 1)

    gamma = zeros(Int, p)
    gamma[[1, 2, 5, 9]] .= 1

    beta = zeros(p)
    beta[[1, 2, 5, 9]] .= [1.25, -0.90, 0.65, 1.10]

    y = mu .+ X * beta .+ sqrt(sigma2) .* randn(n)
    parameters = JZSParameters(mu, sqrt(sigma2), g, beta, gamma)

    return (
        y = y,
        X = X,
        parameters = parameters,
        ancillary = AncillaryData(y, X),
        predictor_names = ["x$(i)" for i in 1:p],
        n = n,
        p = p,
        mu = mu,
        sigma2 = sigma2,
        g = g,
    )
end

function _scalar_full_conditional_payload(label::AbstractString, dist, qprobs, n_draws::Integer)
    draws = rand(dist, n_draws)
    theoretical = Statistics.quantile(dist, qprobs)
    observed = Statistics.quantile(draws, qprobs)
    abs_error = abs.(observed .- theoretical)
    return (
        label = label,
        theoretical_quantiles = theoretical,
        observed_quantiles = observed,
        qq_correlation = Statistics.cor(theoretical, observed),
        max_abs_quantile_error = maximum(abs_error),
        mean_abs_quantile_error = Statistics.mean(abs_error),
        series_labels = String[],
    )
end

function _beta_full_conditional_payload(parameters::JZSParameters, ancillary::AncillaryData, qprobs, n_draws::Integer, predictor_names::AbstractVector{<:AbstractString})
    dist = get_fc_β(parameters, ancillary, MOMS2())
    active_idx = findall(isone, dist.indicator)

    draws = Matrix{Float64}(undef, n_draws, length(active_idx))
    work = similar(parameters.β)
    for i in 1:n_draws
        Distributions.rand!(Random.default_rng(), dist, work)
        draws[i, :] .= @view(work[active_idx])
    end

    observed = reduce(hcat, [Statistics.quantile(view(draws, :, j), qprobs) for j in axes(draws, 2)])
    theoretical = reduce(hcat, [
        Distributions.quantile(
            Distributions.Normal(dist.slab_distribution.μ[j], sqrt(dist.slab_distribution.Σ[j, j])),
            qprobs,
        ) for j in axes(draws, 2)
    ])
    abs_error = abs.(observed .- theoretical)

    return (
        label = "beta",
        theoretical_quantiles = theoretical,
        observed_quantiles = observed,
        qq_correlation = Statistics.cor(vec(theoretical), vec(observed)),
        max_abs_quantile_error = maximum(abs_error),
        mean_abs_quantile_error = Statistics.mean(abs_error),
        series_labels = String.(predictor_names[active_idx]),
    )
end

function _full_conditional_validation(settings, seed::Integer)
    fixture = _build_full_conditional_fixture(seed)
    parameters = fixture.parameters
    ancillary = fixture.ancillary
    qprobs = collect(settings.full_conditional_prob_step:settings.full_conditional_prob_step:(1 - settings.full_conditional_prob_step))

    payloads = (
        mu = _scalar_full_conditional_payload("mu", get_fc_μ(parameters, ancillary, MOMS2()), qprobs, settings.full_conditional_draws),
        sigma2 = _scalar_full_conditional_payload("sigma^2", get_fc_σ²(parameters, ancillary, MOMS2()), qprobs, settings.full_conditional_draws),
        g = _scalar_full_conditional_payload("g", get_fc_g(parameters, ancillary, MOMS2()), qprobs, settings.full_conditional_draws),
        beta = _beta_full_conditional_payload(parameters, ancillary, qprobs, settings.full_conditional_draws, fixture.predictor_names),
    )

    metrics = DF.DataFrame(
        parameter = [payloads.mu.label, payloads.sigma2.label, payloads.g.label, payloads.beta.label],
        qq_correlation = [payloads.mu.qq_correlation, payloads.sigma2.qq_correlation, payloads.g.qq_correlation, payloads.beta.qq_correlation],
        max_abs_quantile_error = [payloads.mu.max_abs_quantile_error, payloads.sigma2.max_abs_quantile_error, payloads.g.max_abs_quantile_error, payloads.beta.max_abs_quantile_error],
        mean_abs_quantile_error = [payloads.mu.mean_abs_quantile_error, payloads.sigma2.mean_abs_quantile_error, payloads.g.mean_abs_quantile_error, payloads.beta.mean_abs_quantile_error],
        comparison = fill(">=", 4),
        threshold = fill(settings.full_conditional_qq_correlation_threshold, 4),
        pass = map(value -> value >= settings.full_conditional_qq_correlation_threshold, [payloads.mu.qq_correlation, payloads.sigma2.qq_correlation, payloads.g.qq_correlation, payloads.beta.qq_correlation]),
    )

    return fixture, payloads, metrics
end

function _create_agreement_figure(predictor_df::DF.DataFrame)
    fig = CairoMakie.Figure(size = (1300, 420))
    colors = (moms = :dodgerblue3, rjmcmc = :darkorange2)
    x_positions = 1:DF.nrow(predictor_df)

    ax1 = CairoMakie.Axis(
        fig[1, 1],
        title = "Posterior inclusion probabilities",
        xlabel = "BAS",
        ylabel = "Custom sampler",
    )
    CairoMakie.ablines!(ax1, 0, 1, color = :gray65, linestyle = :dash)
    CairoMakie.scatter!(ax1, predictor_df.exact_incl_prob, predictor_df.moms_incl_prob, color = colors.moms, label = "MoMS")
    CairoMakie.scatter!(ax1, predictor_df.exact_incl_prob, predictor_df.rjmcmc_incl_prob, color = colors.rjmcmc, label = "RJMCMC")
    CairoMakie.axislegend(ax1, position = :rb)

    ax2 = CairoMakie.Axis(
        fig[1, 2],
        title = "Model-averaged beta means",
        xlabel = "BAS",
        ylabel = "Custom sampler",
    )
    CairoMakie.ablines!(ax2, 0, 1, color = :gray65, linestyle = :dash)
    CairoMakie.scatter!(ax2, predictor_df.exact_beta, predictor_df.moms_beta, color = colors.moms, label = "MoMS")
    CairoMakie.scatter!(ax2, predictor_df.exact_beta, predictor_df.rjmcmc_beta, color = colors.rjmcmc, label = "RJMCMC")

    ax3 = CairoMakie.Axis(
        fig[1, 3],
        title = "Absolute inclusion-probability error",
        xlabel = "Predictor",
        ylabel = "Absolute error",
        xticks = (collect(x_positions), predictor_df.predictor),
    )
    ax3.xticklabelrotation = pi / 4
    CairoMakie.lines!(ax3, x_positions, predictor_df.abs_incl_prob_error_moms, color = colors.moms, label = "MoMS")
    CairoMakie.scatter!(ax3, x_positions, predictor_df.abs_incl_prob_error_moms, color = colors.moms)
    CairoMakie.lines!(ax3, x_positions, predictor_df.abs_incl_prob_error_rjmcmc, color = colors.rjmcmc, label = "RJMCMC")
    CairoMakie.scatter!(ax3, x_positions, predictor_df.abs_incl_prob_error_rjmcmc, color = colors.rjmcmc)
    CairoMakie.axislegend(ax3, position = :rt)

    return fig
end

function _create_full_conditional_figure(payloads)
    fig = CairoMakie.Figure(size = (1200, 330))
    palette = [:dodgerblue3, :darkorange2, :forestgreen, :firebrick2, :goldenrod3, :mediumpurple4]

    for (i, payload) in enumerate((payloads.mu, payloads.sigma2, payloads.g, payloads.beta))
        ax = CairoMakie.Axis(
            fig[1, i],
            title = payload.label,
            xlabel = "Theoretical quantiles",
            ylabel = i == 1 ? "Observed quantiles" : "",
        )
        CairoMakie.ablines!(ax, 0, 1, color = :gray65, linestyle = :dash)

        if payload.theoretical_quantiles isa AbstractMatrix
            for j in axes(payload.theoretical_quantiles, 2)
                color = palette[mod1(j, length(palette))]
                label = isempty(payload.series_labels) ? nothing : payload.series_labels[j]
                CairoMakie.scatter!(ax, payload.theoretical_quantiles[:, j], payload.observed_quantiles[:, j], color = color, markersize = 7, label = label)
            end
            if !isempty(payload.series_labels) && length(payload.series_labels) <= 6
                CairoMakie.axislegend(ax, position = :rb)
            end
        else
            CairoMakie.scatter!(ax, payload.theoretical_quantiles, payload.observed_quantiles, color = :dodgerblue3, markersize = 7)
        end
    end

    return fig
end

function _warning_message(agreement_metrics::DF.DataFrame, full_conditional_metrics::DF.DataFrame)
    warnings = String[]
    for row in eachrow(agreement_metrics)
        row.pass || push!(warnings, "$(row.sampler) $(row.metric)")
    end
    for row in eachrow(full_conditional_metrics)
        row.pass || push!(warnings, "full conditional $(row.parameter)")
    end
    return isempty(warnings) ? "none" : join(warnings, "; ")
end

function run_linear_validation(; mode::AbstractString = "quick", seed::Integer = 2026, force::Bool = false, supplement_root::AbstractString = normpath(joinpath(@__DIR__, "..", "..")))
    settings = linear_validation_settings(mode)
    paths = linear_validation_paths(supplement_root, mode, seed)
    mkpath(paths.artifact_root)

    CairoMakie.activate!()

    results = _load_or_run_linear_benchmark(settings, paths; force = force, seed = seed)
    predictor_df = _linear_predictor_comparison(results)
    agreement_metrics = _agreement_metrics_table(predictor_df, settings)
    full_conditional_fixture, full_conditional_payloads, full_conditional_metrics = _full_conditional_validation(settings, seed)

    agreement_figure = _create_agreement_figure(predictor_df)
    full_conditional_figure = _create_full_conditional_figure(full_conditional_payloads)
    CairoMakie.save(paths.agreement_figure, agreement_figure)
    CairoMakie.save(paths.full_conditional_figure, full_conditional_figure)

    metadata = DF.DataFrame(
        mode = [mode],
        seed = [seed],
        generated_at = [Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")],
        julia_version = [string(VERSION)],
        dataset = ["diabetes example"],
        n_obs = [size(results.X, 1)],
        n_predictors = [size(results.X, 2)],
        benchmark_n_samples = [settings.benchmark_n_samples],
        benchmark_n_warmup = [settings.benchmark_n_warmup],
        full_conditional_draws = [settings.full_conditional_draws],
        bas_reference = ["BAS via RCall"],
        full_conditional_state = ["synthetic design with N=$(full_conditional_fixture.n), P=$(full_conditional_fixture.p), fixed active set {1,2,5,9}"],
    )

    warning_message = _warning_message(agreement_metrics, full_conditional_metrics)
    checks_total = DF.nrow(agreement_metrics) + DF.nrow(full_conditional_metrics)
    checks_passed = count(identity, agreement_metrics.pass) + count(identity, full_conditional_metrics.pass)
    overall_pass = checks_passed == checks_total
    status = DF.DataFrame(
        overall_status = [overall_pass ? "PASS" : "FAIL"],
        overall_pass = [overall_pass],
        critical_checks_passed = [checks_passed],
        critical_checks_total = [checks_total],
        warnings = [warning_message],
    )

    CSV.write(paths.metadata, metadata)
    CSV.write(paths.status, status)
    CSV.write(paths.predictor_comparison, predictor_df)
    CSV.write(paths.bas_agreement_metrics, agreement_metrics)
    CSV.write(paths.full_conditional_metrics, full_conditional_metrics)

    return (
        paths = paths,
        settings = settings,
        metadata = metadata,
        status = status,
        predictor_comparison = predictor_df,
        bas_agreement_metrics = agreement_metrics,
        full_conditional_metrics = full_conditional_metrics,
    )
end