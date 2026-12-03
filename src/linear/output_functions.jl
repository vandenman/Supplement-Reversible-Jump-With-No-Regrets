import PrettyTables
import StatsBase
import Printf

function _get_estimates_bas(fit_bas::NamedTuple)
    return (
        beta = Vector{Float64}(fit_bas.β_BAS_R[4:end]),
        gamma = fit_bas.incl_probs_BAS_R,
    )
end

function _get_estimates_self(fit::NamedTuple)
    return (
        beta = fit.estimates.beta,
        gamma = fit.incl_probs,
    )
end

function _get_beta_sds_bas(fit_bas::NamedTuple)
    return fit_bas.sds[2:end]
end

function _get_beta_sds_self(fit::NamedTuple)
    return vec(StatsBase.std(fit.samples.beta, dims = 1))
end

function _format_fixed_3(x)
    return isnan(x) ? "." : Printf.@sprintf("%.3f", x)
end

function _format_int_with_commas(x)
    isnan(x) && return "."
    value = string(round(Int, x))
    parts = String[]
    while ncodeunits(value) > 3
        pushfirst!(parts, value[end-2:end])
        value = value[1:end-3]
    end
    pushfirst!(parts, value)
    return join(parts, ",")
end

function _combined_table_rows(colnames, fit_bas, fit_moms, fit_rjmcmc)
    exact = _get_estimates_bas(fit_bas)
    moms = _get_estimates_self(fit_moms)
    rjmcmc = _get_estimates_self(fit_rjmcmc)

    exact_sd = _get_beta_sds_bas(fit_bas)
    moms_sd = _get_beta_sds_self(fit_moms)
    rjmcmc_sd = _get_beta_sds_self(fit_rjmcmc)

    rows = Matrix{Any}(undef, length(colnames), 12)
    for i in eachindex(colnames)
        rows[i, :] = [
            colnames[i],
            _format_fixed_3(exact.gamma[i]),
            _format_fixed_3(rjmcmc.gamma[i]),
            _format_fixed_3(moms.gamma[i]),
            "",
            _format_fixed_3(exact.beta[i]),
            _format_fixed_3(rjmcmc.beta[i]),
            _format_fixed_3(moms.beta[i]),
            "",
            _format_fixed_3(exact_sd[i]),
            _format_fixed_3(rjmcmc_sd[i]),
            _format_fixed_3(moms_sd[i]),
        ]
    end
    return rows
end

function indicator_ess(x)
    n01 = n10 = 0
    for i in 2:length(x)
        n01 += x[i-1] == 0 && x[i] == 1
        n10 += x[i-1] == 1 && x[i] == 0
    end
    n1 = sum(@view x[1:end-1])
    n0 = length(x) - 1 - n1
    (n0 == 0 || n1 == 0) && return NaN
    switching = n01 / n0 + n10 / n1
    return length(x) * switching / (2 - switching)
end

function _gamma_ess_rows(colnames, fit_moms, fit_rjmcmc, n_samples::Int, n_warmup::Int, moms_runtime::Real, rjmcmc_runtime::Real)
    fits = (fit_moms, fit_rjmcmc)
    ess_mat = mapreduce(hcat, fits) do fit
        map(indicator_ess, eachcol(dropdims(fit.samples.gamma, dims = 3)))
    end
    ess_iter_mat = ess_mat ./ n_samples
    ess_sec_mat = ess_mat * LinearAlgebra.Diagonal(1.0 ./ [moms_runtime, rjmcmc_runtime])

    rows = Matrix{Any}(undef, length(colnames), 6)
    for i in eachindex(colnames)
        rows[i, :] = [
            colnames[i],
            _format_fixed_3(ess_iter_mat[i, 1]),
            _format_fixed_3(ess_iter_mat[i, 2]),
            "",
            _format_int_with_commas(ess_sec_mat[i, 1]),
            _format_int_with_commas(ess_sec_mat[i, 2]),
        ]
    end
    return rows
end

function _write_latex_table(path::AbstractString, data; column_labels)
    comments = isfile(path) ? open(path) do io
        collect(Iterators.takewhile(line -> startswith(line, "%"), eachline(io)))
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
                first_line_merged_column_label = PrettyTables._LATEX__DEFAULT,
                column_label = PrettyTables._LATEX__DEFAULT,
            ),
        )
    end
end

function write_combined_table(colnames, fit_bas, fit_moms, fit_rjmcmc; output_path::AbstractString)
    data = _combined_table_rows(colnames, fit_bas, fit_moms, fit_rjmcmc)
    methods = [PrettyTables.latex_cell"{Exact}"; PrettyTables.latex_cell"{RJMCMC}"; PrettyTables.latex_cell"{MoMS}"]
    headers = [
        [""; PrettyTables.MultiColumn(3, PrettyTables.latex_cell"\textbf{$p(\indicator = 1\mid \bm{y}, \bm{X})$}"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(3, PrettyTables.latex_cell"$\mathbb{E}(\predictors \mid \bm{y},\bm{X})$"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(3, PrettyTables.latex_cell"$\text{SD}(\predictors \mid \bm{y},\bm{X})$")],
        [""; methods; ""; methods; ""; methods],
    ]
    _write_latex_table(output_path, data; column_labels = headers)
end

function write_indicator_ess_table(colnames, fit_moms, fit_rjmcmc; n_samples::Int, n_warmup::Int, moms_runtime::Real, rjmcmc_runtime::Real, output_path::AbstractString)
    data = _gamma_ess_rows(colnames, fit_moms, fit_rjmcmc, n_samples, n_warmup, moms_runtime, rjmcmc_runtime)
    headers = [
        [PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, PrettyTables.latex_cell"{ESS / iter}"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, PrettyTables.latex_cell"{ESS / second}")],
        [PrettyTables.latex_cell"$\predictor$"; PrettyTables.latex_cell"{MoMS}"; PrettyTables.latex_cell"{RJMCMC}"; ""; PrettyTables.latex_cell"{MoMS}"; PrettyTables.latex_cell"{RJMCMC}"],
    ]
    _write_latex_table(output_path, data; column_labels = headers)
end


function inclusion_errors(fit, exact)
    gamma = only(eachslice(fit.samples.gamma; dims=3))
    counts = zeros(Int, length(exact))
    return map(axes(gamma, 1)) do i
        counts .+= view(gamma, i, :)
        maximum(j -> abs(counts[j] / i - exact[j]), eachindex(exact))
    end
end

function write_convergence_table(path, times, errors, runtimes)
    hits = map(e -> findfirst(<=(0.01), e), errors)
    hit_iters = map(h -> isnothing(h) ? "unreached" : _format_int_with_commas(h), hits)
    hit_secs = map((t, h) -> isnothing(h) ? "unreached" : Printf.@sprintf("%.3f", t[h]), times, hits)
    final = map(e -> Printf.@sprintf("%.5f", last(e)), errors)
    iters = map(t -> _format_int_with_commas(length(t)), times)
    secs = map(t -> Printf.@sprintf("%.2f", t), runtimes)
    rows = [
        "Retained iterations / runtime (s)" iters[1] iters[2] "" secs[1] secs[2];
        PrettyTables.latex_cell"First error $\leq 0.01$" hit_iters[1] hit_iters[2] "" hit_secs[1] hit_secs[2];
        "Final error" final[1] final[2] "" final[1] final[2]
    ]
    headers = [
        [PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, "Across iterations"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, "Across time (s)")],
        [""; "{MoMS}"; "{RJMCMC}"; ""; "{MoMS}"; "{RJMCMC}"] .|> PrettyTables.LatexCell,
    ]
    _write_latex_table(path, rows; column_labels = headers)
end

function save_inclusion_error_figure(path, times_moms, errors_moms, times_rjmcmc, errors_rjmcmc)
    # Omit the first 50 retained iterations from the display only.
    n = length(times_moms)
    idx = unique(round.(Int, exp10.(range(log10(51), log10(n), length=min(n - 50, 2000)))))
    fig = CairoMakie.Figure(size = (900, 380))
    axes = [CairoMakie.Axis(fig[1, i], xscale = log10, yscale = log10, xlabel = label)
            for (i, label) in enumerate(("Post-warmup iterations", "Elapsed time including warmup (seconds)"))]
    axes[1].ylabel = "Maximum absolute inclusion-probability error"
    CairoMakie.linkyaxes!(axes...)
    CairoMakie.hideydecorations!(axes[2]; grid = false)
    for (i, ax) in enumerate(axes)
        CairoMakie.lines!(ax, i == 1 ? idx : times_moms[idx], errors_moms[idx], color = :dodgerblue3, label = "MoMS")
        CairoMakie.lines!(ax, i == 1 ? idx : times_rjmcmc[idx], errors_rjmcmc[idx], color = :darkorange2, label = "RJMCMC")
        CairoMakie.hlines!(ax, [0.01], color = :gray45, linestyle = :dash)
    end
    CairoMakie.axislegend(axes[2], position = :rt)
    CairoMakie.save(path, fig)
end
