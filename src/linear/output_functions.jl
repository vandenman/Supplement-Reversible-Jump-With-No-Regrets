import PrettyTables
import MCMCDiagnosticTools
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

function _gamma_ess_rows(colnames, fit_moms, fit_rjmcmc, n_samples::Int, n_warmup::Int, moms_runtime::Real, rjmcmc_runtime::Real)
    fits = (fit_moms, fit_rjmcmc)
    ess_mat = mapreduce(hcat, fits) do fit
        stack(MCMCDiagnosticTools.ess, eachcol(dropdims(fit.samples.gamma, dims = 3)))
    end
    ess_iter_mat = ess_mat ./ (n_samples - n_warmup)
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
    open(path, "w") do io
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

function write_combined_table(colnames, fit_bas, fit_moms, fit_rjmcmc; output_path::AbstractString)
    data = _combined_table_rows(colnames, fit_bas, fit_moms, fit_rjmcmc)
    headers = [
        [""; PrettyTables.MultiColumn(3, PrettyTables.latex_cell"$p(\\indicator = 1\\mid \\bm{y}, \\bm{X})$"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(3, PrettyTables.latex_cell"$\\mathbb{E}(\\predictors \\mid \\bm{y},\\bm{X})$"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(3, PrettyTables.latex_cell"$\\text{SD}(\\predictors \\mid \\bm{y},\\bm{X})$")],
        [""; "Exact"; "RJMCMC"; "MoMS"; ""; "Exact"; "RJMCMC"; "MoMS"; ""; "Exact"; "RJMCMC"; "MoMS"],
    ]
    _write_latex_table(output_path, data; column_labels = headers)
end

function write_indicator_ess_table(colnames, fit_moms, fit_rjmcmc; n_samples::Int, n_warmup::Int, moms_runtime::Real, rjmcmc_runtime::Real, output_path::AbstractString)
    data = _gamma_ess_rows(colnames, fit_moms, fit_rjmcmc, n_samples, n_warmup, moms_runtime, rjmcmc_runtime)
    headers = [
        [PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, "ESS / iter"); PrettyTables.EmptyCells(1); PrettyTables.MultiColumn(2, "ESS / second")],
        [PrettyTables.latex_cell"$\\predictor$"; "MoMS"; "RJMCMC"; ""; "MoMS"; "RJMCMC"],
    ]
    _write_latex_table(output_path, data; column_labels = headers)
end
