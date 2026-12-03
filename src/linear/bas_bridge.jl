import RCall

r_dir = normpath(joinpath(@__DIR__, "..", "..", "R"))

withenv("RENV_CONFIG_SANDBOX_ENABLED" => "FALSE") do
    cd(r_dir) do
        RCall.R"""
            renv::activate(".")
            source(".Rprofile")
            source("do_BAS.R")
        """
    end
end

function bas_lm2(y, X)
    RCall.R"""
        the_data <- list(
            X = $X,
            y = $(y)
        )
        fit <- do_BAS(the_data, 1.0)
        stopifnot(nrow(fit$models) == 2^ncol(the_data$X))
        fit_BAS_R <- fit[-1]
        cf <- coef(fit$obj)
        sds <- cf$postsd
    """
    RCall.@rget fit_BAS_R
    RCall.@rget sds

    β_BAS_R = float.(fit_BAS_R[:estimates])
    incl_probs_BAS_R = fit_BAS_R[:incl_probs]
    return (; β_BAS_R, incl_probs_BAS_R, sds)
end
