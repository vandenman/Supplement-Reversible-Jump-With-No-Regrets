do_BAS <- function(data, rscale) {
  bas_obj <- BAS::bas.lm(y ~ X, data = data, alpha = rscale, prior = "JZS", modelprior = BAS::uniform())

  sort_by_values <- sapply(bas_obj$which, \(x) sum(x[-1] * 10^(length(x) - 1:1)))
  normal_order <- order(sort_by_values)
  models <- do.call(rbind, lapply(bas_obj$which[normal_order], \(x) as.integer(1:NCOL(data$X) %in% x)))

  coefs     <- coef(bas_obj)$postmean
  intercept <- coefs[1]
  betas     <- coefs[-1]
  estimate_names <- c("Intercept", "sigma", "g", paste0("beta_", seq_len(ncol(data$X))))

  list(
    obj              = bas_obj,
    estimates        = setNames(c(intercept, sd(data$y - predict(bas_obj)$fit), NA, betas), estimate_names),
    incl_probs       = coef(bas_obj)$probne0[-1],
    post_modelprobs  = bas_obj$postprobs[normal_order],
    prior_modelprobs = bas_obj$priorprobs[normal_order],
    normal_order     = normal_order,
    models           = models
  )
}