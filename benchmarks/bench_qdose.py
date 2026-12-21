"""15 benchmark tables for qdose-lab.

Exact Fraction population computation unless a table says enumeration
(float algebra, exact multinomial weights) or Monte Carlo.  Paper:
Jiang, Li, Ma & Zhang, arXiv:2612.26083 (Sections 1-3.1 read; the
finite binary-covariate, three-dose population is an analogue, not
the paper's DGP, and no table replicates its simulations).
"""
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdose_lab.core import (  # noqa: E402
    DOSES, base_population, ridge_population, quantile_of,
    expected_check, weighted_check_objective, ls_criterion,
    ftX_norm_sq, kernel_target, hinge_basis, ls_projection,
    plugin_quantile, weighted_cdf, ess, dose_vc, walsh_coefficients, mixed_norm_sq,
    finite_sample_weights, mc_quantile_mse,
)

TAUS = (F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10))


def table(title):
    print(f"\n=== {title} ===")


def main():
    t0 = time.time()
    pop = base_population(strength=F(2))

    table("1. Oracle quantile dose-response vs mean (exact)")
    print("t  mean   " + "  ".join(f"Q{float(tau):.2f}" for tau in TAUS)
          + "   Q.50|x1=0 Q.50|x1=1")
    for t in DOSES:
        dist = pop.outcome_dist(t)
        row = [str(t), f"{float(pop.mean_dose_response(t)):.3f}"]
        row += [f"{float(quantile_of(dist, tau)):.2f}" for tau in TAUS]
        row += [str(quantile_of(pop.outcome_dist(t, lambda x: x[0] == 0),
                                 F(1, 2))),
                str(quantile_of(pop.outcome_dist(t, lambda x: x[0] == 1),
                                 F(1, 2)))]
        print("  ".join(row))

    table("2. Identification (2) exact; naive pi=1 pseudo-true quantile")
    for t in DOSES:
        ok = all(
            weighted_check_objective(pop, t, q, tau,
                                     lambda x: pop.pi(t, x))
            == expected_check(pop.outcome_dist(t), q, tau)
            / pop.dose_prob(t)
            for tau in TAUS for q in pop.outcome_dist(t))
        print(f"t={t} identity(2) exact for all q,tau: {ok}")
    for tau in TAUS:
        oracle, _ = plugin_quantile(pop, 2, tau, lambda x: pop.pi(2, x))
        naive, _ = plugin_quantile(pop, 2, tau, lambda x: F(1))
        print(f"tau={float(tau):.2f} oracle argmin {oracle}  naive {naive}")
    dist = pop.outcome_dist(2)
    for name, pf in (("oracle pi", lambda x: pop.pi(2, x)),
                     ("naive pi=1", lambda x: F(1))):
        sup = max(abs(weighted_cdf(pop, 2, q, pf)
                      - sum(pr for y, pr in dist.items() if y <= q))
                  for q in dist)
        print(f"  sup_q |CDF_hat - CDF| {name}: {sup} = {float(sup):.4f}")

    table("3. LS criterion (6): pi_t minimizer + projection identity")
    t = 2
    base = ls_criterion(pop, t, lambda x: pop.pi(t, x))
    print(f"L_t(pi_t) = {base} = {float(base):.4f}")
    for delta in (F(-1, 2), F(-1, 10), F(1, 10), F(1, 2), F(1)):
        pert = ls_criterion(pop, t,
                            lambda x, d=delta: pop.pi(t, x) + d * (1 + x[0]))
        print(f"  pi_t + {delta}*(1+x1): L diff = {float(pert - base):.4f}"
              f"  (= ||delta*(1+x1)||^2_FtX)")
    for kind in ("const", "linear", "pair_hinge", "saturated"):
        _, pi_hat, _ = ls_projection(pop, t, hinge_basis(2, kind))
        gap = ls_criterion(pop, t, pi_hat) - base
        print(f"  {kind:10s} L(pi_hat)-L(pi_t) = {gap}  "
              f"||pi_hat-pi_t||^2 = {ftX_norm_sq(pop, t, pi_hat)}  "
              f"equal: {gap == ftX_norm_sq(pop, t, pi_hat)}")

    table("4. Hinge-basis ladder at t=2 (exact projection)")
    print("basis      d  err2      max|err|  min pi_hat  ESS     "
          "plugin Q.50")
    for kind in ("const", "linear", "additive", "pair_hinge",
                 "saturated"):
        basis = hinge_basis(2, kind)
        _, pi_hat, vals = ls_projection(pop, 2, basis)
        err2 = ftX_norm_sq(pop, 2, pi_hat)
        maxerr = max(abs(vals[x] - pop.pi(2, x)) for x in pop.xs)
        q, _ = plugin_quantile(pop, 2, F(1, 2), pi_hat)
        print(f"{kind:10s} {len(basis):2d}  {float(err2):.6f}  "
              f"{float(maxerr):.4f}    {float(min(vals.values())):.4f}     "
              f"{float(ess(pop, 2, pi_hat)):.4f}  {q}")

    table("5. XOR propensity: additive floor vs pair hinge (exact)")
    for s in (F(2), F(4), F(9)):
      for inter in (False, True):
        px_ = base_population(strength=s, xor=True, interaction=inter)
        _, pi_lin, _ = ls_projection(px_, 2, hinge_basis(2, "linear"))
        _, pi_pair, _ = ls_projection(px_, 2, hinge_basis(2, "pair_hinge"))
        q_lin, _ = plugin_quantile(px_, 2, F(1, 2), pi_lin)
        q_true, _ = plugin_quantile(px_, 2, F(1, 2),
                                    lambda x: px_.pi(2, x))
        dist = px_.outcome_dist(2)
        sup = max(abs(weighted_cdf(px_, 2, q, pi_lin)
                      - sum(pr for y, pr in dist.items() if y <= q))
                  for q in dist)
        print(f"strength={s} outcome_interaction={inter} "
              f"max pi={max(px_.pi(2, x) for x in px_.xs)} "
              f"linear err2={float(ftX_norm_sq(px_, 2, pi_lin)):.4f} "
              f"pair err2={ftX_norm_sq(px_, 2, pi_pair)} "
              f"sup CDF err linear={float(sup):.4f} "
              f"Q.50 linear {q_lin} oracle {q_true}")

    table("6. Weak overlap sweep (exact, t=2, linear basis)")
    print("strength max pi  ESS     proj err2  sup CDF error")
    for s in (F(1), F(2), F(4), F(9), F(19), F(99)):
        ps = base_population(strength=s)
        _, pi_hat, _ = ls_projection(ps, 2, hinge_basis(2, "linear"))
        dist = ps.outcome_dist(2)
        sup = max(abs(weighted_cdf(ps, 2, q, pi_hat)
                      - sum(pr for y, pr in dist.items() if y <= q))
                  for q in dist)
        sup_naive = max(abs(weighted_cdf(ps, 2, q, lambda x: F(1))
                            - sum(pr for y, pr in dist.items() if y <= q))
                        for q in dist)
        print(f"{str(s):8s} {str(max(ps.pi(2, x) for x in ps.xs)):7s} "
              f"{float(ess(ps, 2, lambda x: ps.pi(2, x))):.4f}  "
              f"{float(ftX_norm_sq(ps, 2, pi_hat)):.6f}   "
              f"supCDF proj={float(sup):.4f} naive={float(sup_naive):.4f}")

    table("7. Kernel-in-dose bandwidth: population target pi*_h (exact)")
    print("h      w(s=0,1,2|t=2)        err2      plugin Q.50  "
          "min pi*_h max pi*_h")
    from qdose_lab.core import kernel_weights
    for h in (F(1, 2), F(1), F(3, 2), F(2), F(3), F(6), F(20)):
        kt = kernel_target(pop, 2, h)
        w = kernel_weights(h, 2)
        q, _ = plugin_quantile(pop, 2, F(1, 2), lambda x: kt[x])
        print(f"{str(h):6s} ({', '.join(str(w[s]) for s in DOSES)})"
              f"{'':6s} {float(ftX_norm_sq(pop, 2, lambda x: kt[x])):.6f}"
              f"  {q}      {float(min(kt.values())):.3f}     "
              f"{float(max(kt.values())):.3f}")

    table("8. Finite-sample weight MSE by enumeration (h=3, ridge=0.01)")
    print("n   LS mse   IPW mse  LS bias2  IPW bias2  P(LS neg) "
          "P(empty cell)")
    for n in (4, 6, 8):
        r = finite_sample_weights(pop, 2, n, hinge_basis(2, "linear"),
                                  h=F(3), ridge=0.01)
        print(f"{n}   {r['ls_mse']:.4f}   {r['ipw_mse']:.4f}   "
              f"{r['ls_bias_norm']:.4f}    {r['ipw_bias_norm']:.4f}     "
              f"{r['ls_neg']:.3f}     {r['empty_cell']:.3f}")

    table("9. LS instability: kernel h x ridge, n=6 enumeration")
    print("h \\ ridge  1e-8        1e-3      1e-2     0.05     "
          "(IPW mse 1.762)")
    for h in (F(1), F(2), F(3), F(6)):
        row = []
        for ridge in (1e-8, 1e-3, 1e-2, 0.05):
            r = finite_sample_weights(pop, 2, 6,
                                      hinge_basis(2, "linear"),
                                      h=h, ridge=ridge)
            row.append(f"{r['ls_mse']:.4g}")
        print(f"h={str(h):4s}     " + "  ".join(f"{v:10s}" for v in row))

    table("10. Weak overlap finite sample, n=6, h=3, ridge=0.01")
    print("strength max pi  LS mse  IPW mse  P(LS neg) P(IPW>3x max) "
          "E max|err| LS/IPW")
    for s in (F(1), F(2), F(4), F(9), F(19)):
        ps = base_population(strength=s)
        r = finite_sample_weights(ps, 2, 6, hinge_basis(2, "linear"),
                                  h=F(3), ridge=0.01)
        print(f"{str(s):8s} {str(max(ps.pi(2, x) for x in ps.xs)):7s} "
              f"{r['ls_mse']:.4f}  {r['ipw_mse']:.4f}   {r['ls_neg']:.3f}     "
              f"{r['ipw_big']:.3f}         {r['ls_max']:.3f}/{r['ipw_max']:.3f}")

    table("11. Dose-VC coefficients a_tau(t) (exact candidate enum.)")
    for name, zf in (("z=(1,x1) saturated", lambda x: (F(1), F(x[0]))),
                     ("z=(1,x1+x2) misspec",
                      lambda x: (F(1), F(x[0] + x[1])))):
        print(name)
        for t in DOSES:
            for tau in (F(1, 4), F(1, 2), F(3, 4)):
                val, opts = dose_vc(pop, t, tau, zf)
                print(f"  t={t} tau={float(tau):.2f} value={val} "
                      f"n_opt={len(opts)} opts={opts[:4]}")

    table("12. Dimension: ridge vs parity pi, hinge bases (exact)")
    print("p  kind         linear err2  sum_hinge r=4 err2  "
          "sum_hinge full err2")
    for p in (2, 3, 4, 5, 6, 8, 10):
        for kind in ("ridge", "interaction"):
            pr = ridge_population(p, kind)
            errs = []
            for basis in (hinge_basis(p, "linear"),
                          hinge_basis(p, "sum_hinge", r=4),
                          hinge_basis(p, "sum_hinge")):
                _, pi_hat, _ = ls_projection(pr, 2, basis)
                errs.append(float(ftX_norm_sq(pr, 2, pi_hat)))
            print(f"{p}  {kind:12s} {errs[0]:.6f}     {errs[1]:.6f}"
                  f"            {errs[2]:.6f}")

    table("13. Walsh energy and mixed-smoothness size of pi_2 (exact)")
    print("p  kind         E pi^2   interaction energy  mixed norm^2 "
          "(lam=1)  ratio")
    for p in (2, 3, 4, 5, 6):
        for kind in ("ridge", "interaction"):
            pr = ridge_population(p, kind)
            coefs = walsh_coefficients(pr, 2)
            total = sum(c * c for c in coefs.values())
            inter = sum(c * c for S, c in coefs.items() if len(S) >= 2)
            mixed = mixed_norm_sq(pr, 2)
            print(f"{p}  {kind:12s} {float(total):.4f}   {float(inter):.4f}"
                  f"              {float(mixed):.4f}          "
                  f"{float(mixed / total):.2f}")

    table("14. Plug-in weighted CDF: monotonicity, range, sup error")
    _, pi_lin, _ = ls_projection(pop, 2, hinge_basis(2, "linear"))
    px_ = base_population(strength=F(9), xor=True, interaction=True)
    _, pi_xor, vals_xor = ls_projection(px_, 2, hinge_basis(2, "linear"))
    kt = kernel_target(pop, 2, F(3))
    for name, pp, pf in (("oracle", pop, lambda x: pop.pi(2, x)),
                         ("linear proj", pop, pi_lin),
                         ("kernel h=3 target", pop, lambda x: kt[x]),
                         ("xor+interact linear", px_, pi_xor),
                         ("naive pi=1", pop, lambda x: F(1))):
        dist = pp.outcome_dist(2)
        qs = sorted(dist)
        cdfs = [weighted_cdf(pp, 2, q, pf) for q in qs]
        sup = max(abs(c - sum(pr for y, pr in dist.items() if y <= q))
                  for c, q in zip(cdfs, qs))
        mono_viol = sum(1 for a, bb in zip(cdfs, cdfs[1:]) if bb < a)
        print(f"{name:18s} sup err={float(sup):.4f}  "
              f"CDF range [{float(min(cdfs)):.4f}, {float(max(cdfs)):.4f}]"
              f"  monotonicity violations={mono_viol}")
    print(f"  xor linear proj values: "
          f"{ {x: str(v) for x, v in vals_xor.items()} }")

    table("15. Monte Carlo analogue N=1000 p=10 (float, seed fixed; "
          "not the paper DGP)")
    res, q_true = mc_quantile_mse()
    print(f"oracle Q.50(t=2) = {q_true}")
    for name, (bias, mse) in res.items():
        print(f"  {name:8s} bias={bias:+.4f}  mse={mse:.4f}")

    print(f"\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
