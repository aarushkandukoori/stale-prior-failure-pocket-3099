"""Toy illustration on synthetic data.

Question. A benchmark mean is estimated from a few sampled items with
Bayesian quadrature (BQ). The Gaussian process prior over items is built from
the per-item scores of synthetic past models. What happens to the estimate,
and to its 95 percent interval, when the new model fails on a pocket of items
that no past model failed on?

Inspired by Huang et al., ProEval: Proactive Failure Discovery and Efficient
Performance Estimation for Generative AI Evaluation (arXiv:2604.23099).
This is not their code and it makes no claim about their results. Every size,
budget and setting here is this toy's own choice.

The math uses only the Python standard library (no numpy needed). The figure
uses matplotlib when it is installed, otherwise the writer in plain_png.py.
Run from the repo root with: python3 src/run_demo.py
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plain_png  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "results")

SEED = 7
N_ITEMS = 300          # benchmark size
N_PAST = 20            # synthetic past models that define the prior
BASE_ABILITY = (1.0, 0.7, -0.5)  # typical weights on hidden traits 1 to 3
ABILITY_SD = 0.35      # spread of past models around the typical weights
SKILL_SD = 0.4         # spread of past models' overall skill
NEW_SKILL = 0.3        # overall skill of the new model
POCKET_Z = 0.8416      # trait 4 above this marks the pocket (top 20 percent)
DRIFTS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # new model's logit drop in the pocket
BUDGETS = [10, 30]     # items scored per estimate
TRIALS = 300           # random subsets per setting
RATER_SD = 0.03        # noise on each observed score
NUGGET_FRAC = 0.10     # independent prior term, fraction of mean item variance
Z95 = 1.96


def sigmoid(t):
    return 1.0 / (1.0 + math.exp(-t))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_world(rng):
    """Synthetic items (4 hidden traits plus a difficulty) and past models.

    Past models only use traits 1 to 3, so trait 4 never shows up in their
    scores. Each score is a probability of success on that item.
    """
    items = []
    for _ in range(N_ITEMS):
        z = [rng.gauss(0.0, 1.0) for _ in range(4)]
        items.append((z, rng.gauss(0.0, 0.8)))
    past = []
    for _ in range(N_PAST):
        a = [m + rng.gauss(0.0, ABILITY_SD) for m in BASE_ABILITY]
        g = rng.gauss(0.0, SKILL_SD)
        past.append([sigmoid(b + g + dot(a, z[:3])) for z, b in items])
    return items, past


def new_model_scores(items, drift):
    """New model: a typical past model, plus a logit drop inside the pocket."""
    out = []
    for z, b in items:
        logit = b + NEW_SKILL + dot(BASE_ABILITY, z[:3])
        if z[3] > POCKET_Z:
            logit -= drift
        out.append(sigmoid(logit))
    return out


def build_prior(past):
    """Empirical GP prior over items from past models' scores.

    Prior mean mu_i is the past models' mean score on item i. Prior
    covariance is K = G + tau2 * I, where G is the covariance of past scores
    across items. cbar_i is the covariance between item i and the benchmark
    mean, and v0 is the prior variance of the benchmark mean.
    """
    n, m = N_ITEMS, len(past)
    mu = [sum(p[i] for p in past) / m for i in range(n)]
    phi = [[p[i] - mu[i] for p in past] for i in range(n)]
    G = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = dot(phi[i], phi[j]) / (m - 1)
            G[i][j] = v
            G[j][i] = v
    tau2 = NUGGET_FRAC * sum(G[i][i] for i in range(n)) / n
    cbar = [sum(G[i]) / n + tau2 / n for i in range(n)]
    v0 = sum(cbar) / n
    return mu, G, tau2, cbar, v0


def cholesky(A):
    """Lower Cholesky factor of a small symmetric positive definite matrix."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li = L[i]
        for j in range(i + 1):
            Lj = L[j]
            s = A[i][j] - sum(Li[k] * Lj[k] for k in range(j))
            if i == j:
                Li[i] = math.sqrt(max(s, 1e-15))
            else:
                Li[j] = s / Lj[j]
    return L


def forward(L, b):
    """Solve L x = b for lower triangular L."""
    x = []
    for i, Li in enumerate(L):
        x.append((b[i] - sum(Li[k] * x[k] for k in range(i))) / Li[i])
    return x


def run_experiment():
    """Random subsets, shared across drift levels (common random numbers).

    BQ estimate  = mbar + c_S' A^-1 (y_S - mu_S), with A = K_SS + noise.
    BQ variance  = v0 - c_S' A^-1 c_S, which does not depend on y.
    """
    rng = random.Random(SEED)
    items, past = make_world(rng)
    mu, G, tau2, cbar, v0 = build_prior(past)
    mbar = sum(mu) / N_ITEMS
    new = [new_model_scores(items, d) for d in DRIFTS]
    truth = [sum(s) / N_ITEMS for s in new]
    res = {"truth": truth, "v0": v0, "bq": {}, "avg": {}, "cov": {}, "half": {}}
    for n in BUDGETS:
        trng = random.Random(SEED * 1000 + n)
        se_bq = [0.0] * len(DRIFTS)
        se_avg = [0.0] * len(DRIFTS)
        hits = [0] * len(DRIFTS)
        half_sum = 0.0
        for _ in range(TRIALS):
            S = trng.sample(range(N_ITEMS), n)
            noise = [trng.gauss(0.0, RATER_SD) for _ in S]
            A = [[G[i][j] + ((tau2 + RATER_SD ** 2) if i == j else 0.0)
                  for j in S] for i in S]
            L = cholesky(A)
            v = forward(L, [cbar[i] for i in S])
            half = Z95 * math.sqrt(max(v0 - dot(v, v), 1e-12))
            half_sum += half
            for k, scores in enumerate(new):
                y = [scores[i] + e for i, e in zip(S, noise)]
                w = forward(L, [yi - mu[i] for yi, i in zip(y, S)])
                est_bq = mbar + dot(v, w)
                est_avg = sum(y) / n
                se_bq[k] += (est_bq - truth[k]) ** 2
                se_avg[k] += (est_avg - truth[k]) ** 2
                hits[k] += abs(est_bq - truth[k]) <= half
        res["bq"][n] = [math.sqrt(s / TRIALS) for s in se_bq]
        res["avg"][n] = [math.sqrt(s / TRIALS) for s in se_avg]
        res["cov"][n] = [h / TRIALS for h in hits]
        res["half"][n] = half_sum / TRIALS
    return res


def crossover(bq, avg):
    """First drift where BQ RMSE reaches the plain average RMSE."""
    for d, a, b in zip(DRIFTS, bq, avg):
        if a >= b:
            return d
    return "none"


def save_mpl(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.6))
    for n, mk in zip(BUDGETS, ("s", "o")):
        ax1.plot(DRIFTS, res["bq"][n], "-" + mk, color="black", label=f"BQ, n={n}")
        ax1.plot(DRIFTS, res["avg"][n], "--" + mk, color="black",
                 markerfacecolor="white", label=f"plain average, n={n}")
        ax2.plot(DRIFTS, res["cov"][n], "-" + mk, color="black", label=f"BQ, n={n}")
    ax2.axhline(0.95, color="gray", linestyle=":", label="nominal 0.95")
    ax1.set(title="Estimate error", xlabel="pocket drift (logit drop)",
            ylabel="RMSE of benchmark mean")
    ax1.set_ylim(bottom=0)
    ax2.set(title="95% interval coverage", xlabel="pocket drift (logit drop)",
            ylabel="fraction of trials covered")
    ax2.set_ylim(0, 1.05)
    ax1.legend(fontsize=7)
    ax2.legend(fontsize=7, loc="lower left")
    fig.suptitle("Synthetic data, toy illustration. Prior from past models "
                 "vs an unseen failure pocket", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_plain(res, path):
    left, right, legend = [], [], []
    for n, kind in zip(BUDGETS, ("s", "o")):
        left.append((res["bq"][n], 0, kind, True))
        left.append((res["avg"][n], 6, kind, False))
        right.append((res["cov"][n], 0, kind, True))
        legend.append((f"BQ N={n}", 0, kind, True, 0))
        legend.append((f"PLAIN AVERAGE N={n}", 6, kind, False, 0))
    legend.append(("NOMINAL 0.95 (RIGHT)", 3, None, False, 120))
    top = 1.15 * max(max(res["bq"][n] + res["avg"][n]) for n in BUDGETS)
    xl = "POCKET DRIFT (LOGIT DROP)"
    panels = [
        dict(title="ESTIMATE ERROR", xlabel=xl, ylabel="RMSE OF MEAN",
             ylim=(0.0, top), series=left, ref=None),
        dict(title="95% INTERVAL COVERAGE", xlabel=xl, ylabel="FRACTION COVERED",
             ylim=(0.0, 1.05), series=right, ref=0.95),
    ]
    plain_png.save_two_panel(
        path, "SYNTHETIC DATA. PRIOR FROM PAST MODELS VS AN UNSEEN FAILURE POCKET",
        DRIFTS, panels, legend)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res = run_experiment()
    print("Toy illustration on synthetic data.")
    print(f"{N_ITEMS} items, {N_PAST} past models, {TRIALS} random subsets per setting.")
    print(f"Prior sd of the benchmark mean before sampling: {math.sqrt(res['v0']):.4f}")
    for n in BUDGETS:
        print(f"\nBudget n={n}. Mean BQ 95% half width {res['half'][n]:.4f}")
        print("drift  true mean  RMSE BQ  RMSE plain avg  BQ coverage")
        for k, d in enumerate(DRIFTS):
            print(f"{d:5.1f}  {res['truth'][k]:9.4f}  {res['bq'][n][k]:7.4f}  "
                  f"{res['avg'][n][k]:14.4f}  {res['cov'][n][k]:11.2f}")
        print(f"First drift where BQ RMSE reaches plain average RMSE: "
              f"{crossover(res['bq'][n], res['avg'][n])}")
    n0, n1 = BUDGETS
    dmax = int(DRIFTS[-1])
    out = {
        "items": N_ITEMS,
        "trials": TRIALS,
        "budget_small": n0,
        "budget_large": n1,
        f"rmse_bq_n{n0}_d0": round(res["bq"][n0][0], 4),
        f"rmse_avg_n{n0}_d0": round(res["avg"][n0][0], 4),
        f"rmse_bq_n{n0}_d{dmax}": round(res["bq"][n0][-1], 4),
        f"rmse_avg_n{n0}_d{dmax}": round(res["avg"][n0][-1], 4),
        f"cover_bq_n{n0}_d0": round(res["cov"][n0][0], 3),
        f"cover_bq_n{n0}_d{dmax}": round(res["cov"][n0][-1], 3),
        f"cover_bq_n{n1}_d{dmax}": round(res["cov"][n1][-1], 3),
        f"crossover_drift_n{n0}": crossover(res["bq"][n0], res["avg"][n0]),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    fig_path = os.path.join(OUT_DIR, "figure.png")
    try:
        save_mpl(res, fig_path)
        how = "matplotlib"
    except Exception:
        save_plain(res, fig_path)
        how = "built-in PNG writer (matplotlib not available)"
    print(f"\nWrote results/results.json and results/figure.png using {how}.")


if __name__ == "__main__":
    main()
