"""Exact-rational laboratory for quantile dose-response estimation via
local ReLU least-squares weights (arXiv:2612.26083)."""
from .core import (  # noqa: F401
    DOSES, Population, base_population, ridge_population,
    quantile_of, check_loss, expected_check, quantile_argmin_set,
    weighted_check_objective, ls_criterion, ftX_norm_sq,
    kernel_weights, kernel_target, hinge_basis, ls_projection,
    plugin_quantile, weighted_cdf, ess, dose_vc, walsh_coefficients, mixed_norm_sq,
    finite_sample_weights, mc_quantile_mse, solve_exact, solve_float,
)
