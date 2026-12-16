# Linear regression benchmark used in the supplement.

using StableRNGs: StableRNG
import CairoMakie
import PrettyTables
import GLM

include(joinpath(@__DIR__, "..", "src", "utils", "output_paths.jl"))
include(joinpath(@__DIR__, "..", "src", "linear", "bas_bridge.jl"))
include(joinpath(@__DIR__, "..", "src", "utils", "data_readers.jl"))
include(joinpath(@__DIR__, "..", "src", "linear", "mcmc_functions.jl"))
include(joinpath(@__DIR__, "..", "src", "linear", "output_functions.jl"))

n_samples = 1_000_000
n_warmup = 100_000
tables_dir = manuscript_output_dir("tables")

y, X, colnames = load_running_example()
LinearAlgebra.BLAS.set_num_threads(1)
RCall.R"stopifnot(as.character(getRversion()) == '4.5.3'); set.seed(2026)"
bas_lm2(y, X)  # Compile the enumeration bridge before timing.
time_enumerate = @elapsed fit_enumerate = bas_lm2(y, X)

function timed_chain(make_sampler, seed, adaptive, niter, nburn)
    times = zeros(niter, 1)
    rng = StableRNG(seed)
    GC.gc()
    started_ns = time_ns()
    elapsed = @elapsed fit = mysampler((X = X, y = y), make_sampler(nburn);
        niter, nburn, rng, draw_times = times, started_ns, verbose = false,
        within_move_from_fc = true, within_move_from_fc_during_warmup = !adaptive)
    return fit, elapsed, vec(times)
end

make_moms(n) = MOMS2(BetaAdaptiveRWNormalProposal(size(X, 2), n ÷ 2, n ÷ 2))
make_rjmcmc(n) = MOMS2(BetaForsterProposal(y, X))
timed_chain(make_moms, 2026, true, 2000, 500)
timed_chain(make_rjmcmc, 2027, false, 2000, 500)
fit_moms, time_moms, times_moms = timed_chain(make_moms, 2026, true, n_samples, n_warmup)
fit_rjmcmc, time_rjmcmc, times_rjmcmc = timed_chain(make_rjmcmc, 2027, false, n_samples, n_warmup)

exact_beta = fit_enumerate.β_BAS_R[4:end]
exact_gamma = fit_enumerate.incl_probs_BAS_R
summary_rows = Matrix{Any}(undef, length(colnames), 7)
for i in eachindex(colnames)
	summary_rows[i, :] = [
		colnames[i],
		exact_beta[i],
		fit_rjmcmc.estimates.beta[i],
		fit_moms.estimates.beta[i],
		exact_gamma[i],
		fit_rjmcmc.incl_probs[i],
		fit_moms.incl_probs[i],
	]
end
PrettyTables.pretty_table(
	summary_rows;
	column_labels = ["Predictor", "Exact β", "RJMCMC β", "MoMS β", "Exact p", "RJMCMC p", "MoMS p"],
)

isdir(tables_dir) || mkpath(tables_dir)
write_combined_table(colnames, fit_enumerate, fit_moms, fit_rjmcmc; output_path = joinpath(tables_dir, "combinedTable.tex"))
write_indicator_ess_table(colnames, fit_moms, fit_rjmcmc; n_samples = n_samples, n_warmup = n_warmup, moms_runtime = time_moms, rjmcmc_runtime = time_rjmcmc, output_path = joinpath(tables_dir, "essTableGammaRounded.tex"))

figures_dir = mkpath(manuscript_output_dir("figures"))
errors_moms = inclusion_errors(fit_moms, exact_gamma)
errors_rjmcmc = inclusion_errors(fit_rjmcmc, exact_gamma)
write_convergence_table(joinpath(tables_dir, "linearTimings.tex"),
    (times_moms, times_rjmcmc), (errors_moms, errors_rjmcmc), (time_moms, time_rjmcmc))
@info "Enumeration runtime (s)" time_enumerate
save_inclusion_error_figure(joinpath(figures_dir, "linearInclusionError.pdf"),
    times_moms, errors_moms, times_rjmcmc, errors_rjmcmc)

results = (
	fits = (exact = fit_enumerate, moms = fit_moms, rjmcmc = fit_rjmcmc),
	timings = (exact = time_enumerate, moms = time_moms, rjmcmc = time_rjmcmc),
)
