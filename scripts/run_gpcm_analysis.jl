using StableRNGs: StableRNG
# GPCM analysis used in the supplement.
# Supports optional flags:
#   --quick-sim    run quick_simulation_supplement()
#   --force        force reruns instead of loading cached results

include(joinpath(@__DIR__, "..", "src", "utils", "output_paths.jl"))
include(joinpath(@__DIR__, "..", "src", "gpcm", "mcmc_functions.jl"))
include(joinpath(@__DIR__, "..", "src", "gpcm", "output_functions.jl"))

supplement_root = normpath(joinpath(@__DIR__, ".."))
cache_root = joinpath(supplement_root, "cache", "stable_julia$(VERSION)")

function quick_simulation_supplement(; results_root = joinpath(cache_root, "gpcm", "simulation"), force::Bool = false)
	CairoMakie.activate!()

	n_obs, n_items, n_cats, n_dims = 200, 15, 5, 3
	X, parameters = simulate_gpcm(n_obs, n_items, n_cats, n_dims, [4.0, 3.0, 2.0]; rng = StableRNG(1234))

	fitted_models_dir = joinpath(results_root, "fitted_models")
	figures_dir = joinpath(results_root, "figures")
	!isdir(results_root) && mkpath(results_root)
	!isdir(fitted_models_dir) && mkpath(fitted_models_dir)
	!isdir(figures_dir) && mkpath(figures_dir)

	datasetname = "sim_quick"
	fullmodel_result_path = make_objfilename(fitted_models_dir, datasetname, "fullmodel_result.jld2")
	momsmodel_result_path = make_objfilename(fitted_models_dir, datasetname, "momsmodel_result.jld2")
	sim_params_path = make_objfilename(fitted_models_dir, datasetname, "parameters.jld2")

	n_samples = 50_000
	n_warmup = 5_000

	if !isfile(sim_params_path)
		JLD2.jldsave(sim_params_path, true; parameters = parameters)
	end

	if force || !isfile(fullmodel_result_path)
		log_message("[Simulation] Sampling full model (custom MCMC)")
		chn_full = gpcm_mcmc(X, n_cats, n_dims; rng = StableRNG(1235), n_samples = n_samples, n_warmup = n_warmup, variable_selection = false, verbose = true)
		JLD2.jldsave(fullmodel_result_path, true; chn_full = chn_full)
	else
		log_message("[Simulation] Loading full model from disk")
		chn_full = JLD2.load(fullmodel_result_path, "chn_full")
	end

	if force || !isfile(momsmodel_result_path)
		log_message("[Simulation] Sampling MOMS model (custom MCMC)")
		chn_moms = gpcm_mcmc(X, n_cats, n_dims; rng = StableRNG(1236), n_samples = n_samples, n_warmup = n_warmup, variable_selection = true, verbose = true)
		JLD2.jldsave(momsmodel_result_path, true; chn_moms = chn_moms)
	else
		log_message("[Simulation] Loading MOMS model from disk")
		chn_moms = JLD2.load(momsmodel_result_path, "chn_moms")
	end

	log_message("[Simulation] max Rhat (full) = $(max_rhat(chn_full))")
	log_message("[Simulation] max Rhat (moms) = $(max_rhat(chn_moms))")

	fig_shrinkage = shrinkage_plot(chn_full, chn_moms)
	fig_mpm = mpm_plot(chn_full, chn_moms)

	gamma_mean_moms = get_γ_mean(chn_moms)
	mpm = gamma_mean_moms .> 0.5
	alpha_bma = get_α_mean(chn_moms)
	alpha_mpm = alpha_bma .* mpm
	alpha_full = get_α_mean(chn_full)

	fig_factor_structure = plot_factor_structure(alpha_mpm, title = "Factor Loadings Median Probability Model")

	norms_full = map(norm, eachrow(alpha_full))
	norms_moms = map(norm, eachrow(alpha_mpm))
	fig_shrinkage_norm = shrinkage_plot(reshape(norms_full, :, 1), reshape(norms_moms, :, 1))
	fig_shrinkage_norm.content[1].title = "Shrinkage of the norm of α"

	fig_full_validation = create_figure([:β, :α_offdiag, :α_diag, :θ], chn_full, parameters, title = "Full Model")
	fig_moms_validation = create_figure([:β, :α_offdiag, :α_diag, :θ, :γ], chn_moms, parameters, title = "MOMS Model")

	file_name_methods = (
		(make_figfilename(figures_dir, datasetname, "shrinkage_plot"), fig_shrinkage),
		(make_figfilename(figures_dir, datasetname, "shrinkage_norm_plot"), fig_shrinkage_norm),
		(make_figfilename(figures_dir, datasetname, "mpm"), fig_mpm),
		(make_figfilename(figures_dir, datasetname, "factor_structure"), fig_factor_structure),
		(make_figfilename(figures_dir, datasetname, "full_model_validation"), fig_full_validation),
		(make_figfilename(figures_dir, datasetname, "moms_model_validation"), fig_moms_validation),
	)
	save_figures(file_name_methods; overwrite = force)

	tables_dir = mkpath(manuscript_output_dir("tables", results_root))
	write_estimates_table(chn_full, tables_dir, datasetname, "full")
	write_estimates_table(chn_moms, tables_dir, datasetname, "moms")

	return nothing
end

function healthcare_analysis_supplement(; results_root = joinpath(cache_root, "gpcm", "healthcare_400k"), force::Bool = false)
	CairoMakie.activate!()

	fitted_models_dir = joinpath(results_root, "fitted_models")
	figures_dir = joinpath(results_root, "figures")
	supplement_figures_dir = manuscript_output_dir("figures")
	!isdir(results_root) && mkpath(results_root)
	!isdir(fitted_models_dir) && mkpath(fitted_models_dir)
	!isdir(figures_dir) && mkpath(figures_dir)
	!isdir(supplement_figures_dir) && mkpath(supplement_figures_dir)

	datasetname = "health_care"

	healthcare_data = load_healthcare_dataset()
	dataset = healthcare_data.dataset
	M = healthcare_data.M
	Q = healthcare_data.Q

	@show extrema(vec(dataset))
	@assert extrema(vec(dataset)) == (0, M - 1)

	initial_values_result_path = make_objfilename(fitted_models_dir, datasetname, "initial_values_result.jld2")
	fullmodel_result_path = make_objfilename(fitted_models_dir, datasetname, "fullmodel_result.jld2")
	momsmodel_result_path = make_objfilename(fitted_models_dir, datasetname, "momsmodel_result.jld2")

	n_samples = 400_000
	n_warmup = 20_000

	if force || !isfile(initial_values_result_path)
		log_message("[Healthcare] Computing initial values")
		ell_pi = LogTargetDensityMGPCMManGrad(dataset, M, Q)
		fullmodel = gpcm_test_custom_rrule(ell_pi)
		map_estimate = maximum_a_posteriori(StableRNG(5678), fullmodel; adtype = AutoMooncake(; config = nothing))
		init_theta = gpcm_map_parameters(map_estimate, ell_pi)
		JLD2.jldsave(initial_values_result_path, true; init_θ = init_theta)
	else
		log_message("[Healthcare] Loading initial values from disk")
		init_theta = JLD2.load(initial_values_result_path, "init_θ")
		ell_pi = LogTargetDensityMGPCMManGrad(dataset, M, Q)
	end

	if force || !isfile(fullmodel_result_path)
		log_message("[Healthcare] Sampling full model (custom MCMC)")
		chn_full = gpcm_mcmc(dataset, M, Q; rng = StableRNG(5679), n_samples = n_samples, n_warmup = n_warmup, variable_selection = false, verbose = true, init = GPCMState(ell_pi, init_theta))
		JLD2.jldsave(fullmodel_result_path, true; chn_full = chn_full)
	else
		log_message("[Healthcare] Loading full model from disk")
		chn_full = JLD2.load(fullmodel_result_path, "chn_full")
	end

	if force || !isfile(momsmodel_result_path)
		log_message("[Healthcare] Sampling MOMS model (custom MCMC)")
		chn_moms = gpcm_mcmc(dataset, M, Q; rng = StableRNG(5680), n_samples = n_samples, n_warmup = n_warmup, variable_selection = true, verbose = true, init = GPCMState(ell_pi, init_theta))
		JLD2.jldsave(momsmodel_result_path, true; chn_moms = chn_moms)
	else
		log_message("[Healthcare] Loading MOMS model from disk")
		chn_moms = JLD2.load(momsmodel_result_path, "chn_moms")
	end

	log_message("[Healthcare] max Rhat (full) = $(max_rhat(chn_full))")
	log_message("[Healthcare] max Rhat (moms) = $(max_rhat(chn_moms))")

	fig_shrinkage = shrinkage_plot(chn_full, chn_moms)
	fig_mpm = mpm_plot(chn_full, chn_moms)

	gamma_mean_moms = get_γ_mean(chn_moms)
	mpm = gamma_mean_moms .> 0.5
	alpha_bma = get_α_mean(chn_moms)
	alpha_mpm = alpha_bma .* mpm
	alpha_full = get_α_mean(chn_full)

	fig_factor_structure = plot_factor_structure(alpha_mpm, title = "Factor Loadings Median Probability Model")

	norms_full = map(norm, eachrow(alpha_full))
	norms_moms = map(norm, eachrow(alpha_mpm))
	fig_shrinkage_norm = shrinkage_plot(reshape(norms_full, :, 1), reshape(norms_moms, :, 1))
	fig_shrinkage_norm.content[1].title = "Shrinkage of the norm of α"

	file_name_methods = (
		(make_figfilename(figures_dir, datasetname, "shrinkage_plot"), fig_shrinkage),
		(make_figfilename(figures_dir, datasetname, "shrinkage_norm_plot"), fig_shrinkage_norm),
		(make_figfilename(figures_dir, datasetname, "mpm"), fig_mpm),
		(make_figfilename(figures_dir, datasetname, "factor_structure"), fig_factor_structure),
	)
	save_figures(file_name_methods; overwrite = force)

	# Also write the manuscript-facing figures directly to supplement figures/
	supplement_file_name_methods = (
		(make_figfilename(supplement_figures_dir, datasetname, "shrinkage_plot"), fig_shrinkage),
		(make_figfilename(supplement_figures_dir, datasetname, "shrinkage_norm_plot"), fig_shrinkage_norm),
		(make_figfilename(supplement_figures_dir, datasetname, "mpm"), fig_mpm),
		(make_figfilename(supplement_figures_dir, datasetname, "factor_structure"), fig_factor_structure),
	)
	save_figures(supplement_file_name_methods; overwrite = true)

	tables_dir = mkpath(manuscript_output_dir("tables", results_root))
	write_estimates_table(chn_full, tables_dir, datasetname, "full")
	write_estimates_table(chn_moms, tables_dir, datasetname, "moms")

	return nothing
end

run_quick_sim = any(==("--quick-sim"), ARGS)
force = any(==("--force"), ARGS)

if run_quick_sim
	println("[gpcm] Running quick simulation (force=$(force))")
	quick_simulation_supplement(; force = force)
end

println("[gpcm] Running healthcare analysis (force=$(force))")
healthcare_analysis_supplement(; force = force)
println("[gpcm] GPCM analysis completed")
