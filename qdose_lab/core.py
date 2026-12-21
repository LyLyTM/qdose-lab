"""Exact-rational laboratory for quantile dose-response estimation via
local ReLU least-squares weights (Jiang, Li, Ma & Zhang,
arXiv:2612.26083, submitted 16 Dec 2026).

The paper treats a continuous dose T, covariates X in [0,1]^p, the
conditional quantile dose-response function (CQDRF)
Q_tau(t, z) = inf{q : P(Y*(t) <= q | Z = z) >= tau}   (Sec. 2),
identified under SUTVA / positivity / unconfoundedness (Assumption 1) by

    Q_tau(t, .) = argmin_q E[ pi_t(X) rho_tau(Y - q) | T = t ],   (2)
    pi_t(x) = 1 / f_{T|X}(t | x)          (inverse generalized PS),

with a dose-varying-coefficient model Q_tau(t, z) = a_tau(t)^T z (3)-(4)
estimated by kernel-weighted check loss (5), (13).  The weight pi_t is
estimated directly, not by inverting an estimated GPS: pi_t is the
minimizer of the local least-squares criterion

    L_t(pi) = E[pi(X)^2 | T = t] f_T(t) - 2 E[pi(X)]   (+ const)  (6)-(7)

over a two-layer ReLU network class (8), with empirical criterion (10)
using a kernel in the dose.  Approximation theory: if pi_t lies in the
mixed fractional Sobolev ball W_mix^{m, 1/2+eps} (Definitions 1-2), the
ReLU approximator breaks the curse of dimensionality at rate
r^{-1/2-1/p} with Fourier moment v_{f,m} <= const * M(eps)^p
(Theorem 1); the weight estimator converges at the rate of Theorem 2
and the CQDRF/CQTE estimators are asymptotically normal (Theorem 3).

This laboratory is the finite-population analogue.  Covariates are
binary, X in {0,1}^p; the dose takes values in {0, 1, 2} (unit
spacing, so the discrete analogue of the GPS density f_{T|X}(t|x) is
the propensity e_t(x) = P(T = t | X = x) and pi_t(x) = 1/e_t(x));
potential outcomes Y*(t) | X have finite rational support.  Everything
population-level is computed exactly with fractions.Fraction:
oracle quantiles, the identification identity (2), the LS criterion
(6) and its projection onto hinge (ReLU) bases, kernel-in-dose
smoothing bias, dose-VC coefficients by exact candidate enumeration,
and Walsh/Fourier energy of pi_t.  Finite-sample moments of the LS
and IPW weight estimators are computed by enumerating all count
vectors of (X, T) types (float linear algebra, exact multinomial
weights); a seeded Monte Carlo table is labelled as such.

Scope: read the abstract and Sections 1-3.1 plus the start of the
simulation settings (4.1) of the HTML full text.  Sections 4 (tables),
5 (real data) and the appendices / supplementary material were not
read in detail; no number below is a replication of the paper's
simulations.  The discrete-dose, binary-covariate population is an
analogue built for exact computation, not the paper's DGP.
"""
from fractions import Fraction as F
from itertools import combinations, product
import math
import random

DOSES = (0, 1, 2)


# ----------------------------------------------------------------------
# Exact linear algebra (Fraction)
# ----------------------------------------------------------------------

def solve_exact(A, b):
    """Solve A g = b exactly; free variables are set to 0 (RREF).

    Returns one exact solution.  Raises ValueError if inconsistent.
    """
    n = len(A)
    m = len(A[0]) if n else 0
    rows = [list(A[i]) + [b[i]] for i in range(n)]
    piv_cols = []
    r = 0
    for c in range(m):
        piv = next((i for i in range(r, n) if rows[i][c] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][c]
        rows[r] = [v / pv for v in rows[r]]
        for i in range(n):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [rows[i][j] - f * rows[r][j] for j in range(m + 1)]
        piv_cols.append(c)
        r += 1
        if r == n:
            break
    for i in range(r, n):
        if all(rows[i][c] == 0 for c in range(m)) and rows[i][m] != 0:
            raise ValueError("inconsistent system")
    g = [F(0)] * m
    for i, c in enumerate(piv_cols):
        g[c] = rows[i][m]
    return g


def solve_float(A, b, ridge=0.0):
    """Gaussian elimination with partial pivoting (float)."""
    n = len(A)
    rows = [list(A[i]) + [b[i]] for i in range(n)]
    for i in range(n):
        rows[i][i] += ridge
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(rows[i][c]))
        if abs(rows[piv][c]) < 1e-14:
            rows[piv][c] = 1e-14
        rows[c], rows[piv] = rows[piv], rows[c]
        pv = rows[c][c]
        rows[c] = [v / pv for v in rows[c]]
        for i in range(n):
            if i != c and rows[i][c] != 0.0:
                f = rows[i][c]
                rows[i] = [rows[i][j] - f * rows[c][j] for j in range(n + 1)]
    return [rows[i][n] for i in range(n)]


# ----------------------------------------------------------------------
# Finite population
# ----------------------------------------------------------------------

class Population:
    """X in {0,1}^p, dose in DOSES, Y*(t)|X finite rational support.

    px[x]        : P(X = x)
    e[t][x]      : P(T = t | X = x)          (discrete GPS)
    ydist[t][x]  : list of (y, P(Y*(t) = y | X = x))
    Unconfoundedness holds by construction: Y*(t) indep T | X.
    """

    def __init__(self, px, e, ydist):
        self.xs = sorted(px)
        self.p = len(self.xs[0])
        self.px = px
        self.e = e
        self.ydist = ydist
        assert sum(px.values()) == 1
        for x in self.xs:
            assert sum(e[t][x] for t in DOSES) == 1
            for t in DOSES:
                assert sum(pr for _, pr in ydist[t][x]) == 1

    def pi(self, t, x):
        """True inverse-GPS weight pi_t(x) = 1 / e_t(x)."""
        return 1 / self.e[t][x]

    def dose_prob(self, t):
        return sum(self.px[x] * self.e[t][x] for x in self.xs)

    def outcome_dist(self, t, cond=None):
        """Law of Y*(t) (optionally given cond(x) true) as {y: prob}."""
        dist = {}
        tot = F(0)
        for x in self.xs:
            if cond is not None and not cond(x):
                continue
            tot += self.px[x]
            for y, pr in self.ydist[t][x]:
                dist[y] = dist.get(y, F(0)) + self.px[x] * pr
        return {y: pr / tot for y, pr in sorted(dist.items())}

    def mean_dose_response(self, t, cond=None):
        return sum(y * pr for y, pr in self.outcome_dist(t, cond).items())


def quantile_of(dist, tau):
    """Lower tau-quantile inf{q : P(Y <= q) >= tau} of {y: prob}."""
    cum = F(0)
    for y in sorted(dist):
        cum += dist[y]
        if cum >= tau:
            return y
    return max(dist)


def check_loss(v, tau):
    """rho_tau(v) = v (tau - 1(v <= 0))  (paper Sec. 2)."""
    return v * (tau - (1 if v <= 0 else 0))


def expected_check(dist, q, tau):
    return sum(pr * check_loss(y - q, tau) for y, pr in dist.items())


def quantile_argmin_set(dist, tau):
    """All support points minimizing E rho_tau(Y - q); q restricted to
    the support (the objective is piecewise linear with kinks there)."""
    vals = {y: expected_check(dist, y, tau) for y in dist}
    best = min(vals.values())
    return sorted(y for y, v in vals.items() if v == best)


# ----------------------------------------------------------------------
# Population constructors
# ----------------------------------------------------------------------

def _outcome_dist(mu, eps=((-1, F(1, 4)), (0, F(1, 2)), (2, F(1, 4)))):
    return [(mu + d, pr) for d, pr in eps]


def base_population(strength=F(2), p=2, interaction=False, xor=False):
    """Confounded population with rational propensities.

    e_t(x) proportional to prod_j r_{tj}^{x_j} with r = strength for
    the dose favoured by x_j (dose 2 if x_1 = 1, dose 0 if x_2 = 1,
    dose 1 otherwise); strength = 1 is no confounding, large strength
    is weak overlap.  With xor=True the favoured dose depends on
    x_1 XOR x_2 (pure interaction propensity).  Outcome mean
    mu(t, x) = t*x_1 + t^2/2*(1-x_1) + x_2 (+ x_1 x_2 if interaction),
    plus skewed noise eps in {-1, 0, 2} with probs (1/4, 1/2, 1/4):
    dose raises the upper tail more for x_1 = 1 than x_1 = 0.
    """
    xs = list(product((0, 1), repeat=p))
    px = {x: F(1, len(xs)) for x in xs}
    e = {t: {} for t in DOSES}
    ydist = {t: {} for t in DOSES}
    for x in xs:
        if xor:
            fav = 2 if (x[0] ^ x[1]) else 0
            w = {t: (strength if t == fav else F(1)) for t in DOSES}
        else:
            w = {}
            for t in DOSES:
                wt = F(1)
                if t == 2 and x[0]:
                    wt *= strength
                if t == 0 and p > 1 and x[1]:
                    wt *= strength
                if t == 1 and not x[0] and (p == 1 or not x[1]):
                    wt *= strength
                w[t] = wt
        tot = sum(w.values())
        for t in DOSES:
            e[t][x] = w[t] / tot
            mu = t * x[0] + F(t * t, 2) * (1 - x[0])
            if p > 1:
                mu += x[1]
            if interaction and p > 1:
                mu += x[0] * x[1]
            ydist[t][x] = _outcome_dist(mu)
    return Population(px, e, ydist)


def ridge_population(p, kind="ridge"):
    """Uniform X in {0,1}^p; pi_2(x) a ridge function of sum(x)
    (kind='ridge') or a pure interaction (kind='interaction').
    Only the t=2 weight is used; e_2 = 1/pi_2, e_0 = e_1 split rest.
    """
    xs = list(product((0, 1), repeat=p))
    px = {x: F(1, len(xs)) for x in xs}
    e = {t: {} for t in DOSES}
    ydist = {t: {} for t in DOSES}
    for x in xs:
        if kind == "ridge":
            pi2 = 2 + F(sum(x) ** 2, p * p)  # in [2, 3], smooth ridge
        elif kind == "interaction":
            pi2 = 2 + F(1, 2) * (1 if sum(x) % 2 else -1) * 2 \
                if p >= 2 else F(2)
            pi2 = F(3) if sum(x) % 2 else F(2)   # parity interaction
        else:
            raise ValueError(kind)
        e2 = 1 / pi2
        e[2][x] = e2
        e[0][x] = e[1][x] = (1 - e2) / 2
        for t in DOSES:
            ydist[t][x] = _outcome_dist(F(t))
    return Population(px, e, ydist)


# ----------------------------------------------------------------------
# Identification (2) and LS criterion (6)-(7)
# ----------------------------------------------------------------------

def weighted_check_objective(pop, t, q, tau, pi_fun):
    """E[ pi(X) rho_tau(Y - q) | T = t ] with Y = Y*(t) on T = t."""
    tot = F(0)
    for x in pop.xs:
        inner = sum(pr * check_loss(y - q, tau)
                    for y, pr in pop.ydist[t][x])
        tot += pop.px[x] * pop.e[t][x] * pi_fun(x) * inner
    return tot / pop.dose_prob(t)


def ls_criterion(pop, t, pi_fun):
    """L_t(pi) of (6) without the constant: E[pi^2|T=t] f_T(t) - 2E pi,
    discrete analogue f_T(t) = P(T = t)."""
    quad = sum(pop.px[x] * pop.e[t][x] * pi_fun(x) ** 2 for x in pop.xs)
    lin = sum(pop.px[x] * pi_fun(x) for x in pop.xs)
    return quad - 2 * lin


def ftX_norm_sq(pop, t, pi_fun):
    """||pi - pi_t||^2_{F_tX} = E[(pi(X)-pi_t(X))^2 1(T=t)] (Sec. 1)."""
    return sum(pop.px[x] * pop.e[t][x] * (pi_fun(x) - pop.pi(t, x)) ** 2
               for x in pop.xs)


def kernel_weights(h, t):
    """Normalized discrete triangular kernel over DOSES:
    w_h(s, t) = K((s-t)/h) / sum_{s'} K((s'-t)/h), K(u)=max(1-|u|,0).
    Unit dose spacing; w -> 1(s=t) as h -> 0, w -> 1/3 as h -> inf."""
    raw = {s: max(F(0), 1 - abs(F(s - t)) / h) for s in DOSES}
    tot = sum(raw.values())
    return {s: raw[s] / tot for s in DOSES}


def kernel_target(pop, t, h):
    """Population minimizer of the kernel criterion (10) over all pi:
    pi*_h(x) = 1 / sum_s e_s(x) w_h(s, t).  h -> 0 gives pi_t."""
    w = kernel_weights(h, t)
    return {x: 1 / sum(pop.e[s][x] * w[s] for s in DOSES)
            for x in pop.xs}


# ----------------------------------------------------------------------
# Hinge (ReLU) bases and LS projection
# ----------------------------------------------------------------------

def hinge_basis(p, kind="additive", r=None):
    """Basis functions phi(x) (exact rational values on {0,1}^p).

    kind='const'     : [1]
    kind='linear'    : [1, x_j]                      (g_0 of (8), m=2)
    kind='additive'  : linear + relu(x_j - 1/2), relu(1/2 - x_j)
                       (on binary x these duplicate x_j / 1-x_j:
                       the additive class is exactly the linear one)
    kind='sum_hinge' : [1, relu(sum x - c)] c = 0..p-1  (ridge hinges)
    kind='pair_hinge': linear + relu(x_j + x_k - 3/2) = x_j x_k
    kind='saturated' : all subset products prod_{j in S} x_j
    kind='directions': [1] + first r hinges relu(w.x - c) over
                       w in {+-1}^p, c half-integer, lexicographic
    Returns list of (name, fun).
    """
    basis = [("1", lambda x: F(1))]
    if kind == "const":
        return basis
    if kind in ("linear", "additive", "pair_hinge"):
        for j in range(p):
            basis.append((f"x{j+1}", (lambda j: lambda x: F(x[j]))(j)))
    if kind == "additive":
        for j in range(p):
            basis.append((f"relu(x{j+1}-1/2)",
                          (lambda j: lambda x: max(F(0), x[j] - F(1, 2)))(j)))
            basis.append((f"relu(1/2-x{j+1})",
                          (lambda j: lambda x: max(F(0), F(1, 2) - x[j]))(j)))
    elif kind == "sum_hinge":
        # r=None: thresholds at every integer (spans all functions of
        # sum(x)); r given: r thresholds c = j*p/r, j = 0..r-1
        thresholds = [F(c) for c in range(p)] if r is None else \
            [F(j * p, r) for j in range(r)]
        for c in thresholds:
            basis.append((f"relu(sum-{c})",
                          (lambda c: lambda x: max(F(0), sum(x) - c))(c)))
    elif kind == "pair_hinge":
        for j, k in combinations(range(p), 2):
            basis.append((f"relu(x{j+1}+x{k+1}-3/2)",
                          (lambda j, k: lambda x:
                           max(F(0), x[j] + x[k] - F(3, 2)))(j, k)))
    elif kind == "saturated":
        basis = []
        for size in range(p + 1):
            for S in combinations(range(p), size):
                name = "*".join(f"x{j+1}" for j in S) or "1"
                basis.append((name, (lambda S: lambda x:
                                      F(math.prod(x[j] for j in S)))(S)))
    elif kind == "directions":
        hinges = []
        for w in product((1, -1), repeat=p):
            for c2 in range(-p, p + 1):
                c = F(c2, 2)
                hinges.append((f"relu({w}.x-{c})",
                               (lambda w, c: lambda x: max(
                                   F(0), sum(wi * xi for wi, xi in zip(w, x)) - c))(w, c)))
        basis += hinges[:r]
    elif kind not in ("linear",):
        raise ValueError(kind)
    return basis


def ls_projection(pop, t, basis, h=None):
    """Exact population LS weight: minimize L_t (or its kernel version
    E[pi(X)^2 w_h(T,t)] - 2E pi(X)) over span(basis).

    Normal equations A gamma = b with
    A_jk = E[phi_j phi_k 1(T=t)] (or E[phi_j phi_k w_h(T,t)]),
    b_j  = E[phi_j].  Returns (gamma, pi_fun, values dict)."""
    phis = [f for _, f in basis]
    if h is None:
        wt = {x: pop.px[x] * pop.e[t][x] for x in pop.xs}
    else:
        w = kernel_weights(h, t)
        wt = {x: pop.px[x] * sum(pop.e[s][x] * w[s] for s in DOSES)
              for x in pop.xs}
    A = [[sum(wt[x] * phis[j](x) * phis[k](x) for x in pop.xs)
          for k in range(len(phis))] for j in range(len(phis))]
    b = [sum(pop.px[x] * phis[j](x) for x in pop.xs)
         for j in range(len(phis))]
    gamma = solve_exact(A, b)
    values = {x: sum(g * f(x) for g, f in zip(gamma, phis))
              for x in pop.xs}
    return gamma, (lambda x: values[x]), values


def plugin_quantile(pop, t, tau, pi_fun):
    """Pseudo-true quantile solving (2) with a plug-in weight pi_fun:
    argmin over support of E[pi(X) rho_tau(Y-q) | T=t].  Returns
    (argmin set, objective dict)."""
    dist = pop.outcome_dist(t)
    objs = {q: weighted_check_objective(pop, t, q, tau, pi_fun)
            for q in dist}
    best = min(objs.values())
    return sorted(q for q, v in objs.items() if v == best), objs


def weighted_cdf(pop, t, q, pi_fun):
    """Plug-in CDF E[pi(X) 1(Y<=q)|T=t] / E[pi(X)|T=t].  With the true
    pi_t this equals P(Y*(t) <= q) exactly; with estimated or
    misspecified weights it can leave [0,1] / lose monotonicity if
    pi_fun takes negative values (quantile crossing analogue)."""
    num = F(0)
    den = F(0)
    for x in pop.xs:
        w = pop.px[x] * pop.e[t][x] * pi_fun(x)
        den += w
        num += w * sum(pr for y, pr in pop.ydist[t][x] if y <= q)
    return num / den


def ess(pop, t, pi_fun):
    """Effective sample size ratio of weights pi(X) among T=t units:
    (E[pi|t])^2 / E[pi^2|t] in (0, 1]."""
    pt = pop.dose_prob(t)
    m1 = sum(pop.px[x] * pop.e[t][x] * pi_fun(x) for x in pop.xs) / pt
    m2 = sum(pop.px[x] * pop.e[t][x] * pi_fun(x) ** 2
             for x in pop.xs) / pt
    return m1 * m1 / m2


# ----------------------------------------------------------------------
# Dose-VC coefficients (3)-(4) by exact candidate enumeration
# ----------------------------------------------------------------------

def dose_vc(pop, t, tau, z_fun, pi_fun=None):
    """a_tau(t) = argmin_a E[pi_t(X) rho_tau(Y - a^T Z) | T = t] (4).

    Weighted check loss in a is piecewise linear convex; a minimizer
    is attained at a vertex where d = dim(a) residuals are zero
    (generically), so enumerate all d-subsets of support points,
    solve a^T z_i = y_i exactly, and evaluate.  Returns (best value,
    list of optimal a)."""
    if pi_fun is None:
        pi_fun = lambda x: pop.pi(t, x)
    pts = []  # (z, y, weight) with weight proportional to objective
    for x in pop.xs:
        for y, pr in pop.ydist[t][x]:
            w = pop.px[x] * pop.e[t][x] * pi_fun(x) * pr
            pts.append((z_fun(x), y, w))
    d = len(pts[0][0])

    def objective(a):
        return sum(w * check_loss(y - sum(ai * zi for ai, zi in zip(a, z)),
                                  tau)
                   for z, y, w in pts)

    candidates = []
    for idx in combinations(range(len(pts)), d):
        A = [list(pts[i][0]) for i in idx]
        b = [pts[i][1] for i in idx]
        try:
            a = solve_exact(A, b)
        except ValueError:
            continue
        # keep only genuine vertex solutions (residuals zero on idx)
        if all(sum(ai * zi for ai, zi in zip(a, pts[i][0])) == pts[i][1]
               for i in idx):
            candidates.append(tuple(a))
    if not candidates:
        candidates = [tuple(F(0) for _ in range(d))]
    vals = {a: objective(a) for a in set(candidates)}
    best = min(vals.values())
    return best, sorted(a for a, v in vals.items() if v == best)


# ----------------------------------------------------------------------
# Walsh / Fourier energy of pi_t on {0,1}^p (uniform X)
# ----------------------------------------------------------------------

def walsh_coefficients(pop, t):
    """c_S = E[pi_t(X) (-1)^{sum_{j in S} x_j}] for all S subset [p].
    Parseval: sum_S c_S^2 = E[pi_t^2].  The additive (main-effects)
    projection error in L^2(px) is sum_{|S|>=2} c_S^2 exactly."""
    p = pop.p
    out = {}
    for size in range(p + 1):
        for S in combinations(range(p), size):
            out[S] = sum(pop.px[x] * pop.pi(t, x)
                         * (-1) ** sum(x[j] for j in S) for x in pop.xs)
    return out


def mixed_norm_sq(pop, t, lam=F(1)):
    """Discrete analogue of the mixed-smoothness size: sum_S c_S^2
    prod_{j in S} (1 + lam).  Interaction-heavy pi_t pays a factor
    (1+lam)^{|S|} per Walsh mode, mirroring Definition 2's requirement
    of extra smoothness in every coordinate."""
    return sum(c * c * (1 + lam) ** len(S)
               for S, c in walsh_coefficients(pop, t).items())


# ----------------------------------------------------------------------
# Finite-sample enumeration of weight estimators (float algebra,
# exact multinomial weights over (X, T) count vectors)
# ----------------------------------------------------------------------

def _count_vectors(k, n):
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _count_vectors(k - 1, n - first):
            yield (first,) + rest


def finite_sample_weights(pop, t, n, basis, h=F(1), alpha=F(1, 2),
                          ridge=1e-8):
    """Exact sampling moments (over iid samples of size n) of

    - LS weight pi_hat from empirical criterion (10) analogue:
      gamma = (sum_i w_h(T_i,t) phi phi^T / n + ridge I)^{-1}
              (sum_i phi_i / n),
    - IPW weight pi_ipw(x) = 1 / e_hat_t(x),
      e_hat_t(x) = (count_{x,t} + alpha) / (count_x + 3 alpha),
    - oracle pi_t.

    Enumerates all count vectors of the (x, s) types; probabilities
    are exact Fractions, estimator algebra is float.  Error metric:
    ||pi_hat - pi_t||^2_{F_tX} and max_x |pi_hat(x) - pi_t(x)|.
    Returns dict of exact-probability-weighted float moments.
    """
    types = [(x, s) for x in pop.xs for s in DOSES]
    probs = [pop.px[x] * pop.e[s][x] for x, s in types]
    phis = [f for _, f in basis]
    d = len(phis)
    w = kernel_weights(h, t)
    pi_true = {x: float(pop.pi(t, x)) for x in pop.xs}
    ftw = {x: float(pop.px[x] * pop.e[t][x]) for x in pop.xs}
    acc = {k: 0.0 for k in ("ls_mse", "ipw_mse", "ls_max", "ipw_max",
                            "ls_neg", "ipw_big", "empty_cell",
                            "ls_bias_norm", "ipw_bias_norm")}
    mean_ls = {x: 0.0 for x in pop.xs}
    mean_ipw = {x: 0.0 for x in pop.xs}
    fact_n = math.factorial(n)
    for counts in _count_vectors(len(types), n):
        prob = F(fact_n)
        for c, pr in zip(counts, probs):
            if c:
                prob *= pr ** c / math.factorial(c)
        if prob == 0:
            continue
        pw = float(prob)
        # LS normal equations
        A = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        cell = {}
        for c, (x, s) in zip(counts, types):
            if not c:
                continue
            cell[(x, s)] = c
            fv = [float(f(x)) for f in phis]
            wgt = c * float(w[s]) / n
            for j in range(d):
                b[j] += c * fv[j] / n
                for k in range(d):
                    A[j][k] += wgt * fv[j] * fv[k]
        gamma = solve_float(A, b, ridge=ridge)
        pi_ls = {x: sum(g * float(f(x)) for g, f in zip(gamma, phis))
                 for x in pop.xs}
        pi_ipw = {}
        empty = False
        for x in pop.xs:
            cx = sum(cell.get((x, s), 0) for s in DOSES)
            cxt = cell.get((x, t), 0)
            if cxt == 0:
                empty = True
            e_hat = (cxt + float(alpha)) / (cx + 3 * float(alpha))
            pi_ipw[x] = 1.0 / e_hat
        for name, pi_hat in (("ls", pi_ls), ("ipw", pi_ipw)):
            acc[f"{name}_mse"] += pw * sum(
                ftw[x] * (pi_hat[x] - pi_true[x]) ** 2 for x in pop.xs)
            acc[f"{name}_max"] += pw * max(
                abs(pi_hat[x] - pi_true[x]) for x in pop.xs)
        acc["ls_neg"] += pw * (1.0 if any(v < 0 for v in pi_ls.values())
                               else 0.0)
        acc["ipw_big"] += pw * (1.0 if max(pi_ipw.values())
                                > 3 * max(pi_true.values()) else 0.0)
        acc["empty_cell"] += pw * (1.0 if empty else 0.0)
        for x in pop.xs:
            mean_ls[x] += pw * pi_ls[x]
            mean_ipw[x] += pw * pi_ipw[x]
    acc["ls_bias_norm"] = sum(ftw[x] * (mean_ls[x] - pi_true[x]) ** 2
                              for x in pop.xs)
    acc["ipw_bias_norm"] = sum(ftw[x] * (mean_ipw[x] - pi_true[x]) ** 2
                               for x in pop.xs)
    acc["mean_ls"] = mean_ls
    acc["mean_ipw"] = mean_ipw
    return acc


# ----------------------------------------------------------------------
# Seeded Monte Carlo analogue at paper scale (float, labelled)
# ----------------------------------------------------------------------

def mc_quantile_mse(n=1000, p=10, reps=200, seed=20261221,
                    strength=1.5, tau=0.5, t_target=2):
    """Float MC analogue (NOT the paper's DGP): X ~ Bernoulli(1/2)^p,
    dose favoured by x_1 (dose 2) / x_2 (dose 0) with odds strength,
    Y*(t) = t x_1 + t^2/2 (1-x_1) + x_2 + eps with eps = Exp(1) - 1
    (continuous, skewed; median ln 2 - 1).  Estimators of
    Q_tau(t_target): oracle-weight, LS hinge-basis (linear + sum
    hinges), IPW with cell frequencies on (x_1, x_2) only, and
    unweighted (naive); kernel h = 1 in the dose (triangular, so only
    exact-dose units enter the check loss, neighbours enter the LS
    criterion through h = 3 smoothing there).  Oracle quantile by
    bisection on the exact mixture CDF.  Returns
    ({estimator: (bias, mse)}, q_true)."""
    rng = random.Random(seed)
    # exact oracle: mu(t_target, x) over (x1, x2) in {0,1}^2 uniform
    mus = [t_target * x1 + t_target ** 2 / 2 * (1 - x1) + x2
           for x1 in (0, 1) for x2 in (0, 1)]

    def cdf(q):
        return sum(0.0 if q - mu + 1 <= 0 else 1 - math.exp(-(q - mu + 1))
                   for mu in mus) / 4

    lo, hi = -5.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(mid) < tau:
            lo = mid
        else:
            hi = mid
    q_true = (lo + hi) / 2
    basis = hinge_basis(p, "linear") + hinge_basis(p, "sum_hinge")[1:]
    phis = [f for _, f in basis]
    d = len(phis)
    w_ls = {s: float(kernel_weights(F(3), t_target)[s]) for s in DOSES}
    sums = {k: [0.0, 0.0] for k in ("oracle", "ls", "ipw", "naive")}
    for _ in range(reps):
        sample = []
        for _ in range(n):
            x = tuple(rng.randrange(2) for _ in range(p))
            wt = []
            for s in DOSES:
                v = 1.0
                if s == 2 and x[0]:
                    v *= strength
                if s == 0 and x[1]:
                    v *= strength
                if s == 1 and not x[0] and not x[1]:
                    v *= strength
                wt.append(v)
            tot = sum(wt)
            u = rng.random() * tot
            s = 0
            while u > wt[s]:
                u -= wt[s]
                s += 1
            mu = s * x[0] + s * s / 2 * (1 - x[0]) + x[1]
            eps = -math.log(1 - rng.random()) - 1
            sample.append((x, s, mu + eps))
        A = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        for x, s, y in sample:
            fv = [float(f(x)) for f in phis]
            for j in range(d):
                b[j] += fv[j] / n
                for k in range(d):
                    A[j][k] += w_ls[s] * fv[j] * fv[k] / n
        gamma = solve_float(A, b, ridge=1e-8)
        cell = {}
        for x, s, y in sample:
            cell.setdefault((x[0], x[1]), [0, 0])
            cell[(x[0], x[1])][0] += 1
            if s == t_target:
                cell[(x[0], x[1])][1] += 1

        def pi_oracle(x):
            wt = []
            for s in DOSES:
                v = 1.0
                if s == 2 and x[0]:
                    v *= strength
                if s == 0 and x[1]:
                    v *= strength
                if s == 1 and not x[0] and not x[1]:
                    v *= strength
                wt.append(v)
            return sum(wt) / wt[t_target]

        weight_funs = {
            "oracle": pi_oracle,
            "ls": lambda x: sum(g * float(f(x))
                                for g, f in zip(gamma, phis)),
            "ipw": lambda x: (cell[(x[0], x[1])][0] + 1.5)
                             / (cell[(x[0], x[1])][1] + 0.5),
            "naive": lambda x: 1.0,
        }
        exact_dose = sorted((y, x) for x, s, y in sample
                            if s == t_target)
        for name, wf in weight_funs.items():
            weights = [wf(x) for _, x in exact_dose]
            total_w = sum(weights)
            cum = 0.0
            q_hat = exact_dose[-1][0]
            for (y, _), wgt in zip(exact_dose, weights):
                cum += wgt
                if cum >= tau * total_w:
                    q_hat = y
                    break
            sums[name][0] += q_hat - q_true
            sums[name][1] += (q_hat - q_true) ** 2
    return {k: (v[0] / reps, v[1] / reps) for k, v in sums.items()}, q_true
