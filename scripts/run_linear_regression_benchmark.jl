# Linear regression benchmark used in the supplement.

import PrettyTables
import GLM

include(joinpath(@__DIR__, "..", "src", "linear", "bas_bridge.jl"))
include(joinpath(@__DIR__, "..", "src", "utils", "data_readers.jl"))
include(joinpath(@__DIR__, "..", "src", "linear", "mcmc_functions.jl"))
include(joinpath(@__DIR__, "..", "src", "linear", "output_functions.jl"))

n_samples = 1_000_000
n_warmup = 100_000
tables_dir = abspath(joinpath(@__DIR__, "..", "tables"))

y, X, colnames = load_running_example()
BetaForsterProposal(y, X)

time_enumerate = @elapsed fit_enumerate = bas_lm2(y, X)

moms_sampler = MOMS2(BetaAdaptiveRWNormalProposal(size(X, 2), n_warmup ÷ 2, n_warmup ÷ 2))
time_moms = @elapsed fit_moms = mysampler(
	(X = X, y = y),
	moms_sampler;
	niter = n_samples,
	nburn = n_warmup,
	skip_within_move = false,
	within_move_from_fc = true,
	within_move_from_fc_during_warmup = false,
)

rjmcmc_sampler = MOMS2(BetaForsterProposal(y, X))
time_rjmcmc = @elapsed fit_rjmcmc = mysampler(
	(X = X, y = y),
	rjmcmc_sampler;
	niter = n_samples,
	nburn = n_warmup,
	skip_within_move = false,
	within_move_from_fc = true,
)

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

results = (
	fits = (exact = fit_enumerate, moms = fit_moms, rjmcmc = fit_rjmcmc),
	timings = (exact = time_enumerate, moms = time_moms, rjmcmc = time_rjmcmc),
)
