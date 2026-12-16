# Phase 2 extracted output helpers for the standalone supplement GPCM workflow.

make_objfilename(root, datasetname, basename, ext = "jld2") = joinpath(root, "$(datasetname)_$(basename).$(ext)")
make_figfilename(root, datasetname, basename, ext = "pdf")  = joinpath(root, "$(datasetname)_$(basename).$(ext)")

function save_figures(file_name_methods; overwrite = false)
    for (file_name, fig) in file_name_methods
        if overwrite || !isfile(file_name)
            log_message("Saving figure to $(file_name)")
            Makie.save(file_name, fig)
        else
            log_message("Figure already exists: $(file_name), skipping saving")
        end
    end
end

function chain_seconds(chn::MCMCChains.Chains)
    return MCMCChains.wall_duration(chn)
end

function max_rhat(chn::MCMCChains.Chains)
    rhats = MCMCChains.rhat(chn).nt.rhat
    rhats_clean = filter(!isnan, rhats)
    return isempty(rhats_clean) ? NaN : maximum(rhats_clean)
end

function write_estimates_table(chn::MCMCChains.Chains, results_root::AbstractString, datasetname::AbstractString, label::AbstractString)
    alpha_samples = get_α_samples(chn)
    n_items, n_dims, n_samples = size(alpha_samples)

    secs = chain_seconds(chn)

    estimate_cols = ["Dim $(q)" for q in 1:n_dims]
    efficiency_cols = ["Dim $(q)" for q in 1:n_dims]
    header_top = [PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(n_dims, "Estimate"); PrettyTables.MultiColumn(n_dims, "Efficiency")]
    header_bottom = ["Item"; estimate_cols; efficiency_cols]

    table = Matrix{Any}(undef, n_items, 1 + 2n_dims)
    for item_idx in 1:n_items
        table[item_idx, 1] = "item $(item_idx)"
        for dim_idx in 1:n_dims
            draws = vec(view(alpha_samples, item_idx, dim_idx, :))
            posterior_mean = mean(draws)
            ci = quantile(draws, [0.025, 0.975])
            table[item_idx, 1 + dim_idx] = Printf.@sprintf("%.3f [%.3f, %.3f]", posterior_mean, ci[1], ci[2])

            ess = MCMCDiagnosticTools.ess(draws)
            ess_per_sec = ess / secs
            table[item_idx, 1 + n_dims + dim_idx] = Printf.@sprintf("%.1f", ess_per_sec)
        end
    end

    out_path = joinpath(results_root, "$(datasetname)_$(label)_estimates.tex")
    open(out_path, "w") do io
        PrettyTables.pretty_table(io, table;
            backend = :latex,
            column_labels = [header_top, header_bottom],
            table_format = PrettyTables.LatexTableFormat(
                ;
                borders = PrettyTables.latex_table_borders__booktabs,
                PrettyTables.@latex__all_horizontal_lines,
                PrettyTables.@latex__no_vertical_lines,
                horizontal_lines_at_data_rows = :none
            ),
            style = PrettyTables.LatexTableStyle(
                first_line_column_label = PrettyTables._LATEX__DEFAULT
            )
        )
    end

    return out_path
end
