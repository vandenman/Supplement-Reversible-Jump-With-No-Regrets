import DynamicPPL, Turing, Mooncake, MCMCChains
import Makie

get_mean(chn) = mean(chn).nt.mean
get_lower_ci(chn) = quantile(chn).nt[2]
get_upper_ci(chn) = quantile(chn).nt[end]
get_rhat(chn) = MCMCChains.rhat(chn).nt.rhat

function Λ_from_diag_and_offdiag(Λ_diag::AbstractVector{U1}, Λ_offdiag::AbstractVector{U2}) where {U1,U2}
    Q = length(Λ_diag)
    noffdiag = length(Λ_offdiag)
    K = (Q * (Q + 1) ÷ 2 + noffdiag) ÷ Q
    T = promote_type(eltype(Λ_offdiag), eltype(Λ_diag))
    return Λ_from_diag_and_offdiag!(Matrix{T}(undef, K, Q), Λ_diag, Λ_offdiag)
end
function Λ_from_diag_and_offdiag!(Λ::AbstractMatrix{T}, Λ_diag, Λ_offdiag) where T
    c = 1
    for i in axes(Λ, 2)
        for j in 1:i-1
            Λ[j, i] = zero(T)
        end
        Λ[i, i] = Λ_diag[i]
        for j in i+1:size(Λ, 1)
            Λ[j, i] = Λ_offdiag[c]
            c += 1
        end
    end
    return Λ
end

"""
    cornish_fisher_quantile(p, μ, σ, γ₁, γ₂)

Compute the p-th quantile using the Cornish-Fisher expansion,
given:
- `p`: quantile level (e.g., 0.025, 0.975)
- `μ`: mean
- `σ`: standard deviation
- `γ₁`: skewness
- `γ₂`: excess kurtosis (i.e., kurtosis - 3)
"""
function cornish_fisher_quantile(p, μ, σ, γ₁, γ₂)
    z = Distributions.quantile(Distributions.Normal(), p)
    z2 = z * z
    z3 = z2 * z

    correction = (γ₁ / 6) * (z2 - 1) + (γ₂ / 24) * (z3 - 3z) - (γ₁^2 / 36) * (2z3 - 5z)

    return μ + σ * (z + correction)
end

function extract_parameters(keys_to_plot, chn::MCMCChains.Chains, parameters)

    use_info = :θ ∈ keys_to_plot && haskey(chn.info, :stats_θ) &&
               !any(startswith(string(key), "θ") for key in chn.name_map.parameters)

    # use_info && key == :θ ? (
    #     # could make a wrapper for this to avoid the intermediate arrays
    #     cornish_fisher_quantile.(0.025,
    #         mean.(chn.info.stats_θ.stats),
    #         std.(chn.info.stats_θ.stats),
    #         skewness.(chn.info.stats_θ.stats),
    #         kurtosis.(chn.info.stats_θ.stats)
    # )) : (
    #     get_lower_ci(group(chn, key))
    # )

    # Filter out keys that don't have samples in the chain
    valid_keys = filter(keys_to_plot) do key
        !isempty(MCMCChains.namesingroup(chn, key))
    end

    posterior_means = NamedTuple(
        # key => get_mean(group(chn, key))
        key => (use_info && key == :θ ? (
            vec(mean.(chn.info.stats_θ.stats))
        ) :
                get_mean(group(chn, key))
        )
        for key in valid_keys
    )
    posterior_lower_ci = NamedTuple(
        key => (use_info && key == :θ ? (
            vec(cornish_fisher_quantile.(0.025, mean.(chn.info.stats_θ.stats), std.(chn.info.stats_θ.stats), skewness.(chn.info.stats_θ.stats), kurtosis.(chn.info.stats_θ.stats)))
        ) :
                get_lower_ci(group(chn, key))
        )
        for key in valid_keys
    )
    posterior_upper_ci = NamedTuple(
        # key => get_upper_ci(group(chn, key))
        key => (use_info && key == :θ ? (
            vec(cornish_fisher_quantile.(0.975, mean.(chn.info.stats_θ.stats), std.(chn.info.stats_θ.stats), skewness.(chn.info.stats_θ.stats), kurtosis.(chn.info.stats_θ.stats)))
        ) :
                get_upper_ci(group(chn, key))
        )
        for key in valid_keys
    )


    return (; posterior_means, posterior_lower_ci, posterior_upper_ci, parameters)
end

function extract_parameters(keys_to_plot, map_estimate::Turing.Optimisation.ModeResult, parameters)
    vals = map_estimate.values.array
    nms = map_estimate.values.dicts[1]
    allnms = string.(keys(nms))

    get_indices(key, allnms) = findall(startswith(key), allnms)# for key in keys_to_plot_str]
    posterior_means = NamedTuple(
        key => vals[get_indices(string(key), allnms)]
        for key in keys_to_plot
    )

    return (; posterior_means, parameters)
end


function extract_parameters(keys_to_plot, chn, Q, K)
    posterior_means = NamedTuple(
        key => get_mean(group(chn, key))
        for key in keys_to_plot
    )
    posterior_lower_ci = NamedTuple(
        key => get_lower_ci(group(chn, key))
        for key in keys_to_plot
    )
    posterior_upper_ci = NamedTuple(
        key => get_upper_ci(group(chn, key))
        for key in keys_to_plot
    )
    return (; posterior_means, posterior_lower_ci, posterior_upper_ci)
end

function create_figure(keys_to_plot, results, Q, K, M, N)

    fig = Makie.Figure()
    create_figure!(fig, keys_to_plot, results, Q, K, M, N)
    resize!(fig, 1200, 1200)
    return fig
end

function get_dimensions(parameters)
    N, Q = size(parameters.θ)
    K, M = size(parameters.b)
    return Q, K, M, N
end

function create_figure(keys_to_plot, results::Union{MCMCChains.Chains,Turing.Optimisation.ModeResult}, parameters; title="")

    p = extract_parameters(keys_to_plot, results, parameters)
    Q, K, M, N = get_dimensions(parameters)

    fig = Makie.Figure()
    create_figure!(fig, keys_to_plot, p, Q, K, M, N, title)
    resize!(fig, 1200, 1200)
    return fig
end


function create_figure!(gl, keys_to_plot, results, Q, K, M, N, title="")

    hasci = haskey(results, :posterior_lower_ci) && haskey(results, :posterior_upper_ci)
    if hasci
        posterior_lower_ci = results.posterior_lower_ci
        posterior_upper_ci = results.posterior_upper_ci
    end
    (; posterior_means, parameters) = results

    offdiag_indices = reduce(vcat, [fill(i, K - i) for i in 1:Q])
    colorsM = Makie.wong_colors()[1:M-1] # Colors.distinguishable_colors(M - 1)
    colorsQ = Makie.wong_colors()[M:M+Q-1] # Colors.distinguishable_colors(Q)
    for (i, key) in enumerate(keys_to_plot)
        ii, jj = fldmod1(i, 2)
        if key == :γ
            xlabel = "Posterior mean (Λ)"
            ylabel = "Posterior mean (γ)"
        else
            xlabel = "True"
            ylabel = "Posterior mean"
        end
        ax = Makie.Axis(gl[ii, jj], title=string(key), xlabel=xlabel, ylabel=ylabel)
        if key == :α_offdiag
            color = colorsQ[offdiag_indices]
        elseif key == :α_diag
            color = colorsQ
        elseif key == :θ
            color = repeat(colorsQ, inner=N)
        elseif key == :β
            color = repeat(colorsM, inner=K)
        else
            color = :blue
        end
        if key == :γ
            value_key = haskey(posterior_means, :α_offdiag) ? :α_offdiag : :Λ_offdiag
            retrieval_plot_gamma!(ax, posterior_means.γ, posterior_means[value_key], parameters.γ)
        else
            Makie.ablines!(ax, 0, 1, color=:grey)
            if hasci
                Makie.rangebars!(ax, vec(parameters[key]), posterior_lower_ci[key], posterior_upper_ci[key], color=color)
            end
            Makie.scatter!(ax, vec(parameters[key]), posterior_means[key], color=color)
        end
    end

    if !isempty(title)
        Makie.Label(gl[0, :], title, tellwidth=false, font=:bold)
    end

end

function retrieval_plot_gamma(chn::MCMCChains.Chains, true_γ=nothing)

    α_est = get_α_mean(chn)
    γ_est = get_γ_mean(chn)
    # should vec the above and omit the diagonal and abovediagonal elements
    α_est = [v for (k, v) in pairs(α_est) if k[1] > k[2]]
    γ_est = [v for (k, v) in pairs(γ_est) if k[1] > k[2]]

    return retrieval_plot_gamma(γ_est, α_est, true_γ)
end
function retrieval_plot_gamma(γ_est, α_est, true_γ=nothing)
    fig = Makie.Figure()
    ax = Makie.Axis(fig[1, 1], title="γ vs α", xlabel="α", ylabel="γ")
    retrieval_plot_gamma!(ax, γ_est, α_est, true_γ)
    return fig
end

function retrieval_plot_gamma!(ax, γ_est, α_est, true_γ)

    if isnothing(true_γ)
        shapes = [:circle for _ in γ_est]
        colors = [:blue for _ in γ_est]
    else

        color_dict = Dict(
            (true, true) => :green,
            (true, false) => :purple,
            (false, true) => :red,
            (false, false) => :green,
        )
        shapes = [isone(γ) ? :circle : :rect for γ in true_γ]
        colors = [color_dict[(isone(γ), γ_est_i > 0.5)] for (γ, γ_est_i) in zip(true_γ, γ_est)]
    end

    Makie.scatter!(ax, α_est, γ_est, label="Mean", marker=shapes, color=colors, alpha=0.6, markersize=12)

    if !isnothing(true_γ)

        legend_elements_2 = [
            Makie.MarkerElement(color=col, marker=:circle, markersize=15)
            for col in (:green, :purple, :red)
        ]
        legend_elements = [
            Makie.MarkerElement(color=:grey, marker=:circle, markersize=15, strokecolor=:black);
            Makie.MarkerElement(color=:grey, marker=:rect, markersize=15, strokecolor=:black);
            legend_elements_2
        ]

        Makie.axislegend(ax,
            legend_elements,
            [
                "γ = 1",
                "γ = 0",
                "γ̂ > .5 & γ = 1 or γ̂ < .5 & γ = 0",
                "γ̂ < .5 & γ = 1",
                "γ̂ > .5 & γ = 0"
            ],
            position=:lb,
            backgroundcolor=:transparent
        )
    end

end

function get_ldf_from_turingmodel(model, alg=Turing.NUTS(; adtype=AutoMooncake(; config=nothing)))
    spl = DynamicPPL.Sampler(alg)
    vi = VarInfo(model)
    varinfo_linked = DynamicPPL.link(vi, model)
    ldf = LogDensityFunction(
        model,
        varinfo_linked,
        DynamicPPL.SamplingContext(spl, DynamicPPL.leafcontext(model.context));
        adtype=spl.alg.adtype)
    return ldf
end

function plot_traces(chn, keys_to_plot; max_traces_per_key=7, parameters=nothing, random=true, random_seed=nothing, title="")

    # chn: MCMCChains.Chains object
    # keys_to_plot: e.g. [:β, :α_offdiag, :α_diag, :θ]
    # indices_to_plot: Dict or NamedTuple with keys matching keys_to_plot, values are vectors of indices to plot for each key
    # parameters: optional, for overlaying true values

    # TODO: should do something special for the γ parameter because overlaying binary values is not
    #       very informative

    # Count total number of traces to plot
    ncols = isqrt(length(keys_to_plot))
    nrows = cld(length(keys_to_plot), ncols)

    w = 350
    fig = Makie.Figure(size=w .* (nrows, ncols))

    sub_from_i = 0
    for (i, key) in enumerate(keys_to_plot)

        allnames = MCMCChains.namesingroup(chn, key)
        if isempty(allnames)
            @warn "No samples found for key $key, skipping..."
            sub_from_i += 1
            continue
        end

        no_nms = min(length(allnames), max_traces_per_key)
        if random
            random_seed !== nothing && Random.seed!(random_seed)
            nms = sort!(sample(allnames, no_nms; replace=false))
        else
            nms = allnames[1:no_nms]
        end
        # Extract digits and commas from the parameter names for the title
        title_nms_split = [replace(string(nm), r"[^\d,\[\]]" => "") for nm in nms]
        title_nms = join(title_nms_split, ", ")

        ic, ir = fldmod1(i - sub_from_i, ncols)

        samples_for_trace = Array(chn[:, nms, :])'

        if length(unique(samples_for_trace)) <= 2

            for i in axes(samples_for_trace, 1)
                samples_for_trace[i, :] .+= 2 * (i - 1)#mean(samples_for_trace[i, :])
            end

            # TODO: should construct a y-axis here with appropriate 0 and 1 labels
            ybreaks = 1:2size(samples_for_trace, 1)
            ylabels = [isodd(i) ? "0" : "1" for i in ybreaks]

            # # binary variables
            # sub_gl = fig[ir, ic] = Makie.GridLayout()
            # Makie.Label(sub_gl[0, 1], "$key: $title_nms", tellheight = false, font =:bold)
            # for j in axes(samples_for_trace, 1)
            #     ax = Makie.Axis(sub_gl[j, 1])##=, title = "$key: $(title_nms_split[j])"=#, xlabel = "Iteration", ylabel = "Value")
            #     Makie.lines!(ax, axes(samples_for_trace, 2), samples_for_trace[j, :], label = nms)
            #     if j != size(samples_for_trace, 1)
            #         Makie.hidexdecorations!(ax)
            #         Makie.hidespines!(ax, :b)
            #     end
            # end
            yticks = (ybreaks, ylabels)
            ylimits = extrema(ybreaks) .+ (-0.5, 0.5)
        else
            ylimits = nothing
            yticks = Makie.automatic
        end
        # continuous variables
        ax = Makie.Axis(fig[ir, ic], title="$key: $title_nms", xlabel="Iteration", ylabel="Value",
            limits=(nothing, ylimits), yticks=yticks)
        Makie.series!(ax, samples_for_trace, label=nms)
        # end

    end

    if !isempty(title)
        Makie.Label(fig[0, :], title, tellwidth=false)
    end
    # Makie.resize!(fig, w .* (nrows, ncols))

    fig
end

function plot_factor_loadings(α_est, reverse_coded; title="")

    # reverse_coded_d1 = filter(iseven, reverse_coded)
    # reverse_coded_d2 = filter(isodd,  reverse_coded)

    K = size(α_est, 1)
    Q = size(α_est, 2)

    coding_markers = (:circle, :xcross)
    markers = ifelse.((1:K) .∉ Ref(reverse_coded), coding_markers[1], coding_markers[2])
    # dim_colors = ColorSchemes.viridis[[0., 1.]]
    dim_colors = ColorSchemes.viridis[range(0, 1, length=Q)]
    # this needs information about the actual coding
    cols = dim_colors[repeat(1:Q, K ÷ Q)]
    w = 650
    fig = Makie.Figure(size=(2w, w), fontsize=22)
    for q in 1:Q
        ax1 = Makie.Axis(fig[1, q], title=Makie.L"α_{%$q}")
        Makie.scatter!(ax1, 1:K, α_est[:, q], color=dim_colors[q], marker=markers, markersize=18)
    end
    Makie.Label(fig[1, 0], "Factor Loading", tellheight=false, rotation=pi / 2)
    Makie.Label(fig[2, 1:Q], "Item index", tellwidth=false)

    elems = [
        [Makie.MarkerElement(color=col, marker=:circle, markersize=15) for col in dim_colors][Makie.MarkerElement(color=:black, marker=m, markersize=15) for m in coding_markers]
    ]
    Makie.Legend(fig[1, Q+1], elems,
        # ["Avoidance", "Anxiety", "Normal", "Reverse"],
        ["Dim" .* string.(1:Q); "Normal"; "Reverse"],
        "Hyp. dim \n& coding",
        titlehalign=:left,
        titlevalign=:top,
        gridshalign=:left,
        # halign = :right,
        # valign = :top,
        halign=:left,
        valign=:bottom,
        tellwidth=false,
        backgroundcolor=:transparent,
        margin=ntuple(_ -> 5, 4),
    )
    # CM.linkaxes!(ax1, ax2)

    if !isempty(title)
        Makie.Label(fig[0, 1:Q], title, tellwidth=false)
    end
    return fig
end
plot_factor_loadings(chn::MCMCChains.Chains, reverse_coded; title="") = plot_factor_loadings(get_α_mean(chn), reverse_coded; title=title)


function get_α_mean(chn::MCMCChains.Chains)
    α_offdiag_mean = mean(group(chn, :α_offdiag)).nt.mean
    α_diag_mean = mean(group(chn, :α_diag)).nt.mean
    return Λ_from_diag_and_offdiag(α_diag_mean, α_offdiag_mean)
end

function get_α_samples(chn::MCMCChains.Chains)
    α_offdiag_samples = Array(group(chn, :α_offdiag))
    α_diag_samples = Array(group(chn, :α_diag))
    Q = size(α_diag_samples, 2)
    # the number of elements in the lower triangle (exlcuding the diagonal)
    KQ_sub_choose_Q_2 = size(α_offdiag_samples, 2)
    # the number of elements in the full matrix
    KQ = KQ_sub_choose_Q_2 + Q * (Q + 1) ÷ 2
    K = KQ ÷ Q

    α_samples = similar(α_diag_samples, K, Q, size(α_diag_samples, 1))
    for i in axes(α_samples, 3)
        Λ_from_diag_and_offdiag!(view(α_samples, :, :, i), view(α_diag_samples, i, :), view(α_offdiag_samples, i, :))
    end
    return α_samples
end

function get_γ_samples(chn::MCMCChains.Chains)
    γ_offdiag_samples = Int.(Array(group(chn, :γ)))
    Q = size(group(chn, :α_diag), 2)
    γ_diag_samples = ones(Int, Q)
    # the number of elements in the lower triangle (exlcuding the diagonal)
    KQ_sub_choose_Q_2 = size(γ_offdiag_samples, 2)
    # the number of elements in the full matrix
    KQ = KQ_sub_choose_Q_2 + Q * (Q + 1) ÷ 2
    K = KQ ÷ Q

    γ_samples = similar(γ_offdiag_samples, K, Q, size(γ_offdiag_samples, 1))
    for i in axes(α_samples, 3)
        Λ_from_diag_and_offdiag!(view(γ_samples, :, :, i), γ_diag_samples, view(γ_offdiag_samples, i, :))
    end
    return γ_samples
end

function get_γ_mean(chn::MCMCChains.Chains)
    γ_offdiag_mean = mean(group(chn, :γ)).nt.mean
    Q = size(group(chn, :α_diag), 2)
    γ_diag_mean = ones(Int, Q)
    return Λ_from_diag_and_offdiag(γ_diag_mean, γ_offdiag_mean)
end

function plot_rhats(chn::MCMCChains.Chains, keys_to_plot, multiple_panels=true; latex_titles=keys_to_plot,
    title="Rhat plot", show_legend=true)

    # TODO: this functions could use a mutating plot_rhats!(ax, ...) variant
    rhats = map(keys_to_plot) do key
        MCMCChains.rhat(MCMCChains.group(chn, key)).nt.rhat
    end

    sort!.(rhats)

    # brightblue from bayesplot, https://github.com/stan-dev/bayesplot/blob/20910f5f43a6966291d7495c2548c46c450060b6/R/bayesplot-colors.R#L374-L375
    unique_cols = Colors.parse.(Colors.Colorant, ["#cce5ff", "#99cbff", "#4ca5ff", "#198bff", "#0065cc", "#004c99"])
    unique_cols2 = unique_cols[[1, 3, 5]]

    rhat_bounds = [1.05, 1.1]

    cols = [Vector{eltype(unique_cols2)}(undef, length(rhats[i])) for i in eachindex(rhats)]
    for i in eachindex(rhats)

        rhats_i = rhats[i]
        from = 1
        to = length(rhats_i)
        for j in eachindex(rhat_bounds)
            for k in from:to

                rhats_i[k] <= rhat_bounds[j] && continue
                from = k
                cols[i][1:from] .= unique_cols2[j]
                from += 1
                break
            end
        end
        cols[i][from:end] .= unique_cols2[end]
    end


    if multiple_panels
        ncols = isqrt(length(keys_to_plot))
        nrows = cld(length(keys_to_plot), ncols)
        w = 350
        fig = Makie.Figure(size=w .* (nrows, ncols))
    else
        fig = Makie.Figure()#size = (700, 350))
    end

    gl = fig[1, 1] = Makie.GridLayout()
    for i in eachindex(rhats)

        ic, ir = fldmod1(i, ncols)
        ax = Makie.Axis(gl[ir, ic], title=L"%$(latex_titles[i])")#, xlabel = CM.L"\hat{R}", ylabel = "Paremeter index",
        # xticks = [1.0, 1.025, 1.05, 1.075, 1.1]
        # )
        # vlines!(ax, [1.01, 1.05, 1.1], 0, 1, color = :grey, linestyle = :dash)
        Makie.vlines!(ax, [1.05, 1.1], 0, 1, color=:grey, linestyle=:dash)

        rhats_i = rhats[i]
        cols_i = cols[i]
        Makie.scatter!(ax, rhats_i, eachindex(rhats_i), color=cols_i)
        from = min(1.01, minimum(rhats_i))
        for j in eachindex(rhats_i)
            Makie.lines!(ax, [from, rhats_i[j]], [j; j], color=cols_i[j], alpha=0.1)
        end

    end

    for i in 2:length(rhats)
        Makie.linkxaxes!(gl.content[1].content, gl.content[i].content)
    end

    if !isempty(title)
        Makie.Label(fig[0, :], title, tellwidth=false)
    end
    Makie.Label(fig[1, 0], "Paremeter index", tellheight=false, rotation=pi / 2)
    Makie.Label(fig[2, 1], Makie.L"\hat{R}", tellwidth=false)
    # fig

    if show_legend
        elems = [
            [
                Makie.LineElement(color=col, linestyle=nothing),
                Makie.MarkerElement(color=col, marker=:circle)
            ]
            for col in unique_cols2
        ]

        Makie.Legend(fig[1, 2], elems, [L"\hat{R} \leq 1.05", L"\hat{R} \leq 1.1", L"\hat{R} > 1.1"], halign=:right,
            backgroundcolor=:transparent, framevisible=false, position=:rb,
            margin=(10, 25, 10, 10),
            tellwidth=true, tellheight=false)
    end

    fig

    #=
    # rhats = mapreduce(vcat, keys_to_plot) do param_group
    #     MCMCChains.rhat(MCMCChains.group(chn, param_group)).nt.rhat
    # end

    param_idx = [
        range(
            findfirst(x->startswith(string(x), string(key)), names(chn, :parameters)),
            findlast( x->startswith(string(x), string(key)), names(chn, :parameters))
        )

        for key in keys_to_plot
    ]


    if !isone(first(param_idx[1]))
        param_idx[1] = 1:length(param_idx[1])
    end
    for i in 2:length(param_idx)
        should_start_at = first(param_idx[i-1]) + 1
        if first(param_idx[i]) != should_start_at
            param_idx[i] = should_start_at:should_start_at+length(param_idx[i]) - 1
        end
    end

    rhats_split = copy(rhats)
    for i in eachindex(param_idx)
        sort!(view(rhats_split, param_idx[i]))
    end

    # brightblue from bayesplot, https://github.com/stan-dev/bayesplot/blob/20910f5f43a6966291d7495c2548c46c450060b6/R/bayesplot-colors.R#L374-L375
    unique_cols = Colors.parse.(Colors.Colorant, [
        "#cce5ff", "#99cbff", "#4ca5ff", "#198bff", "#0065cc", "#004c99"
    ])
    unique_cols2 = unique_cols[[1, 3, 5]]

    cols = unique_cols2[[
        if r <= 1.05
            1
        elseif r <= 1.1
            2
        else
            3
        end
        for r in rhats_split
    ]]

    fig = CM.Figure()
    ax = CM.Axis(fig[1, 1], title = L"\hat{R}",
        xlabel = CM.L"\hat{R}", ylabel = "Paremeter index",
        # xticks = [1.0, 1.025, 1.05, 1.075, 1.1]
    )
    # vlines!(ax, [1.01, 1.05, 1.1], 0, 1, color = :grey, linestyle = :dash)
    CM.vlines!(ax, [1.05, 1.1], 0, 1, color = :grey, linestyle = :dash)
    plt1 = CM.scatter!(ax, rhats_split, eachindex(rhats_split), color = cols)
    from = min(1.01, minimum(rhats_split))
    for i in eachindex(rhats_split)
        CM.lines!(ax, [from, rhats_split[i]], [i ; i], color = cols[i], alpha = .1)
    end

    elems = [
        [
            CM.LineElement(color = col, linestyle = nothing),
            CM.MarkerElement(color = col, marker = :circle)
        ]
        for col in unique_cols2
    ]

    CM.axislegend(ax, elems, [L"\hat{R} \leq 1.05", L"\hat{R} \leq 1.1", L"\hat{R} > 1.1"], halign = :right,
        backgroundcolor = :transparent, framevisible = false, position = :rb,
        margin = (10, 25, 10, 10),
        tellwidth = false, tellheight = false)

    fig
    =#
end
