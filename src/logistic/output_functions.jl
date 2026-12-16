using Statistics
import CairoMakie
import DataFrames as DF
import PrettyTables
import MCMCChains
import LaTeXStrings
using Chain: @chain
using Makie
import AlgebraOfGraphics as AoG
import Printf

function _sleep_memory_recall_parameter_renames()
    return [
        "(Intercept)"                            => "Intercept",
        "Delay: delay"                           => "Delay: delay",
        "test_time: PM"                          => "Time: PM",
        "is_lure"                                => "Lure",
        "no_intrusions"                          => "#intrusions",
        "Delay: delay & test_time: PM"           => "Delay: delay × Time: PM",
        "is_lure & no_intrusions"                => "Lure × #intrusions",
        "is_lure & Delay: delay"                 => "Lure × Delay: delay",
        "is_lure & test_time: PM"                => "Lure × Time: PM",
        "is_lure & Delay: delay & test_time: PM" => "Lure × Delay: delay × Time: PM",
    ]
end

function _latex_parameter_label(label::AbstractString)
    return replace(label, "×" => "\$\\times\$", "#intrusions" => "\\#intrusions")
end

function _write_latex_table(path::AbstractString, data; column_labels)
    comments = isfile(path) ? open(path) do io
        collect(Iterators.takewhile(line -> isempty(strip(line)) || startswith(line, "%"), eachline(io)))
    end : String[]
    open(path, "w") do io
        foreach(line -> println(io, line), comments)
        PrettyTables.pretty_table(
            io,
            data;
            backend = :latex,
            alignment = :r,
            column_labels = column_labels,
            table_format = PrettyTables.LatexTableFormat(
                ;
                borders = PrettyTables.latex_table_borders__booktabs,
                PrettyTables.@latex__all_horizontal_lines,
                PrettyTables.@latex__no_vertical_lines,
                horizontal_lines_at_data_rows = :none,
            ),
            style = PrettyTables.LatexTableStyle(
                first_line_column_label = PrettyTables._LATEX__DEFAULT,
            ),
        )
    end
end

function summarize_sleep_memory_recall_fixed_effects(chn_bayes, bernmod)
    beta_chain = MCMCChains.group(chn_bayes, :β)
    beta_samples = Array(beta_chain)
    p_incl = vec(mean(!iszero, beta_samples, dims = 1))

    summstats_fe = MCMCChains.summarystats(beta_chain; etype = :bm)
    est = summstats_fe[:, :mean]
    sd = summstats_fe[:, :std]

    gamma_chain = MCMCChains.Chains(
        map(!iszero, beta_samples),
        [Symbol("γ[$i]") for i in eachindex(MCMCChains.names(beta_chain))],
        info = (; start_time = chn_bayes.info.start_time, stop_time = chn_bayes.info.stop_time),
    )
    gamma_summstats = MCMCChains.summarystats(gamma_chain; etype = :bm)
    gamma_ess_per_sec = gamma_summstats[:, :ess_per_sec]

    beta_ci = MCMCChains.quantile(beta_chain, q = [0.025, 0.975])

    return (
        param_names = bernmod.LMM.feterm.cnames,
        est = est,
        sd = sd,
        p_incl = p_incl,
        gamma_ess_per_sec = gamma_ess_per_sec,
        ci_lower = beta_ci.nt.var"2.5%",
        ci_upper = beta_ci.nt.var"97.5%",
    )
end

function write_sleep_memory_recall_table(path::AbstractString, summary)
    rename_map = Dict(_sleep_memory_recall_parameter_renames())
    order = [1, 4, 2, 3, 5, 6, 7, 8, 9, 10]

    rows = Matrix{Any}(undef, length(summary.param_names), 5)
    for i in eachindex(summary.param_names)
        label = get(rename_map, summary.param_names[i], summary.param_names[i])
        rows[i, :] = [
            PrettyTables.LatexCell(_latex_parameter_label(label)),
            i == 1 ? "." : Printf.@sprintf("%.4f", summary.p_incl[i]),
            Printf.@sprintf("%.4f", summary.est[i]),
            Printf.@sprintf("%.4f", summary.sd[i]),
            isnan(summary.gamma_ess_per_sec[i]) ? "." : Printf.@sprintf("%.4f", summary.gamma_ess_per_sec[i]),
        ]
    end

    _write_latex_table(
        path,
        rows[order, :];
        column_labels = [
            "Parameter",
            PrettyTables.latex_cell"$p(\gamma\mid\bm{y},\bm{X})$",
            PrettyTables.latex_cell"$\mathbb{E}(\bm{\beta}\mid\bm{y},\bm{X})$",
            PrettyTables.latex_cell"$\mathrm{SD}(\bm{\beta}\mid\bm{y},\bm{X})$",
            PrettyTables.latex_cell"$\mathrm{ESS}/\mathrm{second}$",
        ],
    )
end

function save_sleep_memory_recall_coefficient_figure(path::AbstractString, summary)
    rename_pairs = _sleep_memory_recall_parameter_renames()
    rename_map = Dict(rename_pairs)
    df = DF.DataFrame(
        param = [get(rename_map, name, name) for name in summary.param_names],
        est = summary.est,
        ci_lower = summary.ci_lower,
        ci_upper = summary.ci_upper,
    )

    plt = AoG.data(df) * (
        AoG.mapping(:param => "", :est) * AoG.visual(Scatter) +
        AoG.mapping(:param => "", :ci_lower, :ci_upper) * AoG.visual(Rangebars)
    )
    fig = AoG.draw(plt; axis = (xticklabelrotation = π / 5, ylabel = "Estimate"), figure = (; fontsize = 20))
    save(path, fig)
    return fig
end

function save_sleep_memory_recall_interaction_figure(path::AbstractString, dat)
    df_prop = @chain dat begin
        DF.groupby([:Delay, :is_lure])
        DF.combine(:recalled => mean => :prop_recalled, :recalled => length => :n)
    end
    df_prop.is_lure_label = map(x -> x == 1 ? "Lure" : "Studied", df_prop.is_lure)

    df_subj = @chain dat begin
        DF.groupby([:subj, :Delay, :is_lure])
        DF.combine(:recalled => mean => :prop_recalled)
    end
    df_subj.is_lure_label = map(x -> x == 1 ? "Lure" : "Studied", df_subj.is_lure)

    plt =
        AoG.data(df_subj) * AoG.mapping(
            :Delay => "Delay Condition",
            :prop_recalled => "Proportion Recalled",
            color = :is_lure_label => "",
            dodge_x = :is_lure_label,
        ) * AoG.visual(BoxPlot, width = 0.1, alpha = 0.8) +
        AoG.data(df_prop) * AoG.mapping(
            :Delay => "Delay Condition",
            :prop_recalled => "Proportion Recalled",
            color = :is_lure_label => "",
            group = :is_lure_label,
            dodge_x = :is_lure_label,
        ) * (
            AoG.visual(Lines, linewidth = 3, alpha = 0.6) +
            AoG.visual(Scatter, markersize = 5, strokewidth = 2, strokecolor = :white)
        )

    fig = AoG.draw(plt, AoG.scales(DodgeX = (; width = 0.5)); figure = (; fontsize = 20))
    save(path, fig)
    return fig
    for (row_idx, param_idx) in enumerate(order)
        data[row_idx, :] = [
            latex_labels[param_idx],
            p_incl_column[param_idx],
            summary.mean_beta[param_idx],
            summary.sd_beta[param_idx],
            ess_column[param_idx],
        ]
    end

    open(path, "w") do io
        PrettyTables.pretty_table(
            io,
            data;
            backend = :latex,
            column_labels = [
                "Parameter",
                LaTeXStrings.L"p(\gamma\mid\bm{y},\bm{X})",
                LaTeXStrings.L"\mathbb{E}(\bm{\beta}\mid\bm{y},\bm{X})",
                LaTeXStrings.L"\mathrm{SD}(\bm{\beta}\mid\bm{y},\bm{X})",
                LaTeXStrings.L"\mathrm{ESS}/\mathrm{second}",
            ],
            formatters = [PrettyTables.fmt__printf("%.4f")],
            table_format = PrettyTables.LatexTableFormat(
                ;
                borders = PrettyTables.latex_table_borders__booktabs,
                PrettyTables.@latex__all_horizontal_lines,
                PrettyTables.@latex__no_vertical_lines,
                horizontal_lines_at_data_rows = :none,
            ),
            style = PrettyTables.LatexTableStyle(
                first_line_column_label = PrettyTables._LATEX__DEFAULT,
            ),
        )
    end
end

function sleep_memory_recall_coefficient_figure(summary)
    rename_map = sleep_memory_recall_parameter_renames()
    df = DF.DataFrame(
        param = summary.param_names,
        est = summary.mean_beta,
        ci_lower = summary.ci_lower,
        ci_upper = summary.ci_upper,
    )

    plt = AoG.data(df) * AoG.mapping(:param => AoG.renamer(rename_map) => "") * (
        AoG.mapping(:est => "Estimate") * AoG.visual(Scatter) +
        AoG.mapping(:ci_lower, :ci_upper) * AoG.visual(Rangebars)
    )
    return AoG.draw(plt; axis = (xticklabelrotation = π / 5,), figure = (; fontsize = 20))
end

function sleep_memory_recall_interaction_figure(dat)
    df_prop = @chain dat begin
        DF.groupby([:Delay, :is_lure])
        DF.combine(:recalled => mean => :prop_recalled, :recalled => length => :n)
    end
    df_prop.is_lure_label = map(x -> x == 1 ? "Lure" : "Studied", df_prop.is_lure)

    df_subj = @chain dat begin
        DF.groupby([:subj, :Delay, :is_lure])
        DF.combine(:recalled => mean => :prop_recalled)
    end
    df_subj.is_lure_label = map(x -> x == 1 ? "Lure" : "Studied", df_subj.is_lure)

    plt =
        AoG.data(df_subj) * AoG.mapping(
            :Delay => "Delay Condition",
            :prop_recalled => "Proportion Recalled",
            color = :is_lure_label => "",
            dodge_x = :is_lure_label,
        ) * AoG.visual(BoxPlot, width = 0.1, alpha = 0.8) +
        AoG.data(df_prop) * AoG.mapping(
            :Delay => "Delay Condition",
            :prop_recalled => "Proportion Recalled",
            color = :is_lure_label => "",
            group = :is_lure_label,
            dodge_x = :is_lure_label,
        ) * (
            AoG.visual(Lines, linewidth = 3, alpha = 0.6) +
            AoG.visual(Scatter, markersize = 5, strokewidth = 2, strokecolor = :white)
        )

    return AoG.draw(plt, AoG.scales(DodgeX = (; width = 0.5)); figure = (; fontsize = 20))
end