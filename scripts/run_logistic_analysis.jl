using StableRNGs: StableRNG
import DataFrames as DF
import MixedModels as MM
import GLM
import JLD2
import MCMCDiagnosticTools
using Distributions

include(joinpath(@__DIR__, "..", "src", "utils", "output_paths.jl"))
include(joinpath(@__DIR__, "..", "src", "logistic", "mcmc_functions.jl"))
include(joinpath(@__DIR__, "..", "src", "logistic", "output_functions.jl"))
include(joinpath(@__DIR__, "..", "src", "utils", "data_readers.jl"))

supplement_root = normpath(joinpath(@__DIR__, ".."))
workspace_root = normpath(joinpath(supplement_root, ".."))

fits_dir = joinpath(supplement_root, "cache", "logistic")
supplement_figures_dir = manuscript_output_dir("figures")
supplement_tables_dir = manuscript_output_dir("tables")

for dir in (fits_dir, supplement_figures_dir, supplement_tables_dir)
	isdir(dir) || mkpath(dir)
end

cd(supplement_root) do
	sleep_memory_recall = load_sleep_memory_recall_data()
	dat_lure_raw = sleep_memory_recall.lure
	dat_studied_raw = sleep_memory_recall.studied
	dat_full_raw = sleep_memory_recall.full

	dat_lure_raw.is_lure = ones(Int, size(dat_lure_raw, 1))
	dat_studied_raw.is_lure = zeros(Int, size(dat_studied_raw, 1))
	DF.rename!(dat_lure_raw, Dict("Participant.Private.ID" => "subj", "Test.Time" => "test_time", "lure_recalled" => "recalled", "lure_word" => "word"))
	DF.rename!(dat_studied_raw, Dict("Participant.Private.ID" => "subj", "Test.Time" => "test_time", "studied_recalled" => "recalled", "studied_word" => "word"))

	dat = vcat(dat_lure_raw, dat_studied_raw)
	unique_ids = unique(dat.subj)
	dat.subj = indexin(dat.subj, unique_ids)

	dat_full_raw.subj = indexin(dat_full_raw.var"Participant.Private.ID", unique_ids)
	df_intrusions = let
		grouped = DF.groupby(dat_full_raw, :subj)
		DF.combine(grouped, :intrusion => sum => :no_intrusions)
	end
	dat.no_intrusions = df_intrusions.no_intrusions[dat.subj]

	fm = MM.@formula(recalled ~ 1 + Delay * test_time + is_lure * no_intrusions + is_lure * Delay * test_time)
	frm = MM.@formula(recalled ~ 1 + Delay * test_time + is_lure * no_intrusions + is_lure * Delay * test_time + (1|subj) + (1|word))

	freq_fit_path = joinpath(fits_dir, "sleep_memory_recall_logreg_freq.jld2")
	bernmod = if ispath(freq_fit_path)
		JLD2.jldopen(freq_fit_path, "r") do file
			file["bernmod"]
		end
	else
		mm = MM.glmm(frm, dat, MM.Bernoulli())
		JLD2.jldsave(freq_fit_path, true; bernmod = mm)
		mm
	end

	design_mat = GLM.ModelMatrix(GLM.ModelFrame(fm, dat)).m
	@assert design_mat ≈ bernmod.X

	Z_idx_list = Vector{Int64}[
		indexin(dat.subj, unique(dat.subj)),
		indexin(dat.word, unique(dat.word)),
	]

	y = collect(dat.recalled)
	X = design_mat
	prior_σ = truncated(Cauchy(0, 2.5), 0, Inf)

	bayes_fit_path = joinpath(fits_dir, "sleep_memory_recall_logreg_bayes_stable2028_julia$(VERSION).jld2")
	chn_bayes = if ispath(bayes_fit_path)
		JLD2.jldopen(bayes_fit_path, "r") do file
			file["chn_bayes"]
		end
	else
		chn = sample_logreg(y, X, Z_idx_list, prior_σ; rng = StableRNG(2028), no_samples = 50_000, variable_selection = true)
		JLD2.jldsave(bayes_fit_path, true; chn_bayes = chn)
		chn
	end

	rhats = MCMCDiagnosticTools.rhat(chn_bayes)
	println("Max R-hat: $(maximum(rhats.nt.rhat))")

	summary = summarize_sleep_memory_recall_fixed_effects(chn_bayes, bernmod)

	table_path = joinpath(supplement_tables_dir, "logisticRegressionTable.tex")
	interaction_figure_path = joinpath(supplement_figures_dir, "sleep_memory_recall_interaction_lure_delay.pdf")
	coefficient_figure_path = joinpath(supplement_figures_dir, "sleep_memory_recall_logreg_bayes_coef-half-Cauchy.pdf")

	write_sleep_memory_recall_table(table_path, summary)
	save_sleep_memory_recall_interaction_figure(interaction_figure_path, dat)
	save_sleep_memory_recall_coefficient_figure(coefficient_figure_path, summary)

	println("Wrote logistic table to $(table_path)")
	println("Wrote interaction figure to $(interaction_figure_path)")
	println("Wrote coefficient figure to $(coefficient_figure_path)")
end
