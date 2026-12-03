# Phase 2 extracted plotting helpers for the standalone supplement GPCM workflow.

function shrinkage_plot(chn_full::MCMCChains.Chains, chn_moms::MCMCChains.Chains, linkaxes::Bool = true)
    alpha_mean_full = get_α_mean(chn_full)
    alpha_mean_moms = get_α_mean(chn_moms)
    shrinkage_plot(alpha_mean_full, alpha_mean_moms, linkaxes)
end

function shrinkage_plot(alpha_mean_full, alpha_mean_moms, linkaxes::Bool = true)
    n_dims = size(alpha_mean_moms, 2)

    cols = Makie.wong_colors()
    w = 650
    fig = Makie.Figure(size = (2w, w), fontsize = 22)
    for dim_idx in axes(alpha_mean_moms, 2)
        ax = Makie.Axis(fig[1, dim_idx], title = "Dimension $(dim_idx)", xlabel = dim_idx == min(2, n_dims) ? "Item" : "", ylabel = isone(dim_idx) ? "Posterior mean" : "")
        for item_idx in axes(alpha_mean_moms, 1)
            p1 = Makie.Point2(item_idx, alpha_mean_full[item_idx, dim_idx])
            p2 = Makie.Point2(item_idx, alpha_mean_moms[item_idx, dim_idx])
            Makie.lines!(ax, [p1, p2], color = :grey)
        end
        Makie.scatter!(ax, axes(alpha_mean_full, 1), alpha_mean_full[:, dim_idx], color = cols[1], label = "Full Model")
        Makie.scatter!(ax, axes(alpha_mean_moms, 1), alpha_mean_moms[:, dim_idx], color = cols[2], label = "MOMS Model")
    end

    Makie.Legend(fig[1, n_dims + 1], fig.content[1], position = :right, title = "Model", fontsize = 14)
    if linkaxes
        for dim_idx in 2:n_dims
            Makie.linkaxes!(fig.content[1], fig.content[dim_idx])
        end
    end

    return fig
end

function find_interval(vec, x)
    i = searchsortedlast(vec, x)
    return i
end

function mpm_plot(chn_full, chn_moms, linkaxes::Bool = true)
    gamma_mean_moms = get_γ_mean(chn_moms)
    mpm = gamma_mean_moms .> 0.5
    alpha_mean_moms = get_α_mean(chn_moms) .* mpm

    prior_incl = zero(gamma_mean_moms)
    for q in 1:size(gamma_mean_moms, 2)
        prior_incl[q, q] = 1.0
        for k in q + 1:size(gamma_mean_moms, 1)
            prior_incl[k, q] = 0.5
        end
    end
    posterior_odds = gamma_mean_moms ./ (1 .- gamma_mean_moms)
    prior_odds = prior_incl ./ (1 .- prior_incl)
    incl_bf = posterior_odds ./ prior_odds

    incl_bf_cutoffs = [1 / 30, 1 / 10, 1 / 3, 1.0, 3.0, 10.0, 30.0]
    incl_bf_idx = find_interval.(Ref(incl_bf_cutoffs), incl_bf)

    temp = collect(range(0, 90, length = length(incl_bf_cutoffs) ÷ 2 + 1))

    all_incl_bf_rotations = deg2rad.([temp .- 180; reverse(temp)])
    all_incl_bf_colors = ColorSchemes.viridis[range(0, 1, length = length(incl_bf_cutoffs) + 1)]
    incl_bf_rotations = getindex.(Ref(all_incl_bf_rotations), incl_bf_idx .+ 1)
    incl_bf_colors = getindex.(Ref(all_incl_bf_colors), incl_bf_idx .+ 1)

    for q in 1:size(gamma_mean_moms, 2)
        incl_bf_rotations[q, q] = pi / 2
        for k in 1:q
            incl_bf_rotations[k, q] = pi / 2
            incl_bf_colors[k, q] = Colors.RGB(0.5, 0.5, 0.5)
        end
    end

    shapes = (:circle, :xcross, :diamond)
    offsets = (-0.15, 0.0, 0.15)
    w = 650
    fig = Makie.Figure(size = (2w, w), fontsize = 22)
    ax = Makie.Axis(fig[1, 1], title = "Factor Loadings Median Probability Model", xlabel = "Item", ylabel = "Posterior mean",
        xticks = [1, 5, 10, 15])
    for dim_idx in axes(alpha_mean_moms, 2)
        Makie.scatter!(ax, axes(alpha_mean_moms, 1) .+ offsets[dim_idx], alpha_mean_moms[:, dim_idx], color = incl_bf_colors[:, dim_idx], label = "Dimension $(dim_idx)",
            markersize = 16,
            marker = shapes[dim_idx],
        )
    end
    Makie.Colorbar(fig[1, 2], colormap = all_incl_bf_colors,
        ticks = (range(0, 1, length = length(incl_bf_cutoffs) + 1), ["<1/30", "1/10", "1/3", "1", "3", "10", "30", ">30.0"])
    )
    Makie.Legend(fig[1, 3], fig.content[1], position = :right, title = "Dimension",
        framevisible = false)

    return fig
end

function plot_factor_structure(alpha_estimate; title = "")
    n_dims = size(alpha_estimate, 2)
    n_items = size(alpha_estimate, 1)
    graph = SWG.SimpleWeightedGraph()
    Graphs.add_vertices!(graph, n_dims + n_items)

    for dim_idx in axes(alpha_estimate, 2)
        for item_idx in axes(alpha_estimate, 1)
            if !iszero(alpha_estimate[item_idx, dim_idx])
                SWG.add_edge!(graph, dim_idx, item_idx + n_dims, alpha_estimate[item_idx, dim_idx])
            end
        end
    end

    y_dist = 0.05
    x_dist = 1.5
    item_dist = 0.55
    layout = Makie.Point2f[
        Makie.Point2f(-x_dist, y_dist), Makie.Point2f(0, y_dist), Makie.Point2f(x_dist, y_dist),
        [Makie.Point2f(xi + j, 0) for j in (-x_dist, 0, x_dist) for xi in range(-item_dist, item_dist, length = 5)]...,
    ]

    node_labels = [
        "Att", "DHS", "ScD",
        "OA1", "OA12", "OA13", "OA14", "OA18", "OA20",
        "OS3", "OS8", "OS9", "OS17", "OS19",
        "OD4", "OD6", "OD7", "OD10"
    ]
    color_vals = LogExpFunctions.logistic.(2 .* SWG.weight.(Graphs.edges(graph)))
    edge_color_scheme = ColorSchemes.BrBg
    edge_colors = edge_color_scheme[color_vals]

    w = 650
    fig = Makie.Figure(size = (2w, w), fontsize = 22)
    ax = Makie.Axis(fig[1, 1], title = title,
        limits = (nothing, (-(1 / 4) * y_dist, (5 / 4) * y_dist)))
    Makie.hidedecorations!(ax)
    Makie.hidespines!(ax)
    GraphMakie.graphplot!(ax, graph, layout = layout,
        node_size = 64,
        node_color = :white,
        ilabels = node_labels,
        edge_color = edge_colors,
        edge_width = 6,
    )
    Makie.Colorbar(fig[1, 2], colormap = edge_color_scheme,
        ticks = (range(0, 1, length = 5), ["0", "0.25", "0.5", "0.75", "1.0"]),
        label = "Loading",
    )

    return fig
end
