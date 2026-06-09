#!/usr/bin/env python
# coding: utf-8

"""

Context
-------

In nested sampling, a population of live points is maintained.
In multimodal likelihoods, some points are placed in each mode.
In sampling the next point by evolving a randomly picked starting point
with MCMC, the number of points populating each mode is varying.

While in the literature the issue of premature mode die-out has been
mentioned, what is lacking is a thorough analysis of when this can occur.

Mathematical statement
----------------------
I have n variables, initially set to 0 or 1 with probability p. I then iterate through the variables, and randomly set it to 0 or 1 with a probability that is equal to the fraction of variables set to 1. This repeats indefinitely. What is the probability after k iterations, that all variables are 1?

Approach
--------
This problem can be analyzed using a Markov chain approach. We can think of the state of the system at each iteration as a vector that represents the number of variables that are set to 0 and the number of variables that are set to 1. Let's denote these states as (n_0, n_1), where n_0 is the number of variables set to 0, and n_1 is the number of variables set to 1.

Findings
--------
The main numerical findings of this script are:

* Overall, the behaviour is that all curves more or less overlap 
  with probability ~ 50% at iteration number / K^2 / (1 - p) between 1 and 2.
* at low number of live points K and for small modes, 
  collapse probabilities are elevated, and mode collapse is very likely.


(const_0, const_p, const_n, const_pn,
 slope_0, slope_p, slope_p2, slope_n, slope_pn,
 logp_0, logp_p, logp_n, logp_pn) = popt
print(popt)

[-5.40329498e-01 -1.39859538e-01 -4.76627089e-03  2.23329047e-02
  1.32864654e+00 -4.74972393e-01 -5.56883765e-01  1.57984364e-01
  1.32608463e-01  1.12287179e+01  1.83820231e+00 -4.26745567e+00
 -7.39863305e-01]

Conclusions
-----------

A large number of live points (>100) is important for nested sampling
to be robust against premature mode die-out.
The number of nested sampling iterations with multiple modes must be smaller
than the square of the number of live points times the relative importance of the smallest mode.

"""

import numpy as np
import matplotlib.pyplot as plt
import tqdm
import scipy.stats
import joblib
import pandas as pd
from scipy.special import expit
from scipy.optimize import curve_fit


mem = joblib.Memory('.', verbose=False)

def init_vector(n, p):
    # probability to sample i of n give p
    return scipy.stats.binom.pmf(np.arange(n+1), n, p)

def transition_matrix(n, p):
    T = np.zeros((n+1, n+1))
    for i in range(n+1):
        # prob i/n that ith is 1
        T[i,i] = (i / n) * (i / n) + (1 - i / n) * (1 - i / n)
        # up
        if i + 1 <= n:
            # have a zero (prob 1 - i/n), get a 1 (prob i / n)
            T[i, i + 1] = (1 - i / n) * (i / n)
        # down
        if i - 1 >= 0:
            # have a one (prob i/n), get a 0 (prob 1-i/n)
            T[i, i - 1] = (i / n) * (1 - i / n)
    return T

def final_matrix(n, k, p):
    T0 = init_vector(n, p)
    T = transition_matrix(n, p)
    Tk = np.dot(T0, np.linalg.matrix_power(T, k))
    return Tk

def all_ones_probability(T, n, k, p):
    T0 = init_vector(n, p)
    Tk = np.dot(T0, np.linalg.matrix_power(T, k))
    return Tk[-1]

@mem.cache
def monomodal_probability(T, n, k, p):
    T0 = init_vector(n, p)
    Tk = np.dot(T0, np.linalg.matrix_power(T, k))
    return Tk[-1] + Tk[0]

@mem.cache
def monomodal_probabilities(n, k_values, p):
    Tn = transition_matrix(n, p)
    probabilities = []
    for k in tqdm.tqdm(k_values):
        if len(probabilities) > 0 and probabilities[-1] > 0.99:
            probabilities.append(1.0)
        else:
            probabilities.append(monomodal_probability(Tn, n, k, p))
    return np.array(probabilities)


# If not already defined from earlier reply
def bounded_logistic(log_x, intercept, slope):
    return expit(intercept + slope * log_x)

if __name__ == '__main__':
    # Per-curve fits and pooled data assembly
    slopes = []   # per-curve parameter estimates (p0, intercept, slope)
    pooled_k = [] # pooled k values
    pooled_n = [] # pooled n (ni)
    pooled_p = [] # pooled p values
    pooled_y = [] # pooled responses

    Ks = (10, 40, 100, 400, 1000, 4000)
    #Ks = (40, 100, 400, 1000, 4000)

    for ni in Ks:
        color = None
        for p, ls in ((0.5, ':'), (0.95, '--'), (0.99, '-')):
            print(ni, p)
            # Generate k grid and probabilities
            k_values = np.exp(np.linspace(0, np.log(int(100 * ni * ni * (1 - p))), 40)).astype(int)
            probabilities = monomodal_probabilities(ni, k_values, p)
            pfloor = scipy.stats.binom.pmf(0, ni, p) + scipy.stats.binom.pmf(ni, ni, p)
            probs = np.clip(np.array((probabilities - pfloor) / (1 - pfloor), dtype=float), 0.0001, 1.0 - 0.0001)

            # Per-curve predictor: log_x = log(k / (ni^2 * (1-p)))
            k_normed = k_values / (ni * ni * (1 - p))
            # h_p = p * np.log(1 / p) + (1 - p) * np.log(1 / (1 - p))
            # k_normed = k_values / (ni * ni * h_p)
            log_x = np.log(k_normed)

            # Initial guesses for p0, intercept, slope
            y_for_init = np.clip(probs, 1e-4, 1 - 1e-4)
            logit_y = np.log(y_for_init / (1 - y_for_init))
            slope_init, intercept_init = np.polyfit(log_x, logit_y, 1)

            def _onecurve(logx, ic, sc):
                return bounded_logistic(logx, ic, sc)

            try:
                popt_i, _ = curve_fit(
                    _onecurve, log_x, probs,
                    p0=[intercept_init, slope_init],
                    maxfev=20000
                )
            except Exception:
                popt_i = np.array([intercept_init, slope_init])

            intercept_hat, slope_hat = popt_i
            yhat = _onecurve(log_x, intercept_hat, slope_hat)

            #if not np.any(probs < 0.5):
            #    continue
            slopes.append({
                'ni': ni,
                'p': p,
                'one_minus_p': 1.0 - p,
                'intercept': intercept_hat,
                'slope': slope_hat
            })

            # Pool all raw points for the joint fit
            pooled_k.append(k_values.astype(float))
            pooled_n.append(np.full_like(k_values, float(ni), dtype=float))
            pooled_p.append(np.full_like(k_values, float(p), dtype=float))
            pooled_y.append(probs.astype(float))

            l, = plt.plot(k_normed, probs,
                          label=ni if ls == '-' else None, ls=ls, color=color)
            color = l.get_color()

            plt.plot(k_normed, yhat, ls=ls, color=color, linewidth=3, alpha=0.2)

    plt.xlabel('Iteration / n$^2$ / (1 - p)')
    plt.ylabel('Probability of mode collapse after iteration 0 $(P_c - P_0) / (1 - P_0)$')
    plt.xscale('log')
    plt.xlim(1. / 20 * 2, 2 * 20)
    plt.legend(title='number of live points')
    plt.tight_layout()
    plt.savefig('modecollapseevol.pdf')
    plt.close()

    slopes_df = pd.DataFrame(slopes)
    pooled_k = np.concatenate(pooled_k)
    pooled_n = np.concatenate(pooled_n)
    pooled_p = np.concatenate(pooled_p)
    pooled_y = np.concatenate(pooled_y)

    # Combined (pooled) model with linear cross-terms:
    #   intercept       = const_0 + const_p * log1mp + const_n * logn + const_pn * (log1mp * logn)
    #   log(slope - 1)  = slope_0 + slope_p * log1mp + slope_n * logn + slope_pn * (log1mp * logn)
    #   log(p0)         = logp_0  + logp_p  * log1mp + logp_n  * logn + logp_pn  * (log1mp * logn)
    # And log_x = log(k) - 2 log(n) - log(1 - p); prediction uses bounded_logistic(log_x, p0, intercept, slope)

    def combined_model(xdata,
                       const_0, const_p, const_n, const_pn,
                       slope_0, slope_p, slope_p2, slope_p3, slope_n, slope_pn,
                       ):
        it, n, p = xdata
        # Numerically stable log(1 - p)
        log1mp = np.log1p(-p)
        logn = np.log(n)
        cross = log1mp * logn

        intercept = const_0 + const_p * log1mp + const_n * logn + const_pn * cross
        logslopem1 = slope_0 + log1mp * np.exp(slope_p + log1mp * slope_p2 + log1mp**2 * slope_p3 + slope_n * logn + slope_pn * cross)
        slope = np.exp(logslopem1) + 1

        logx = np.log(it) - 2.0 * logn - log1mp
        return bounded_logistic(logx, intercept, slope)

    # Build initial guesses using per-curve summaries with interaction term
    def fit_linear(y, X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return beta

    log1mp_curves = np.log1p(-slopes_df['p'].values)
    logn_curves = np.log(slopes_df['ni'].values)
    X_curves = np.column_stack([
        np.ones(len(slopes_df)),
        log1mp_curves,
        logn_curves,
        log1mp_curves * logn_curves
    ])

    # Intercept regression
    b_const = fit_linear(slopes_df['intercept'].values, X_curves)  # [const_0, const_p, const_n, const_pn]

    # Slope regression on log(slope - 1)
    #slope_minus_1 = np.clip(slopes_df['slope'].values - 1.0, 1e-6, None)
    #log_slope_minus_1 = np.clip(np.log(slope_minus_1), 1e-6, None)
    #b_slope = fit_linear(np.log(log_slope_minus_1), X_curves)  # [slope_0, slope_p, slope_n, slope_pn]
    b_slope = np.zeros(6)  # [slope_0, slope_p, slope_p2, slope_p3, slope_n, slope_pn]
    b_slope[0] = -1.0

    theta0 = np.concatenate([b_const, b_slope])

    # Fit pooled model (best-fit only)
    popt, pcov = curve_fit(
        combined_model,
        (pooled_k, pooled_n, pooled_p),
        pooled_y,
        p0=theta0,
        maxfev=300000
    )

    (const_0, const_p, const_n, const_pn,
     slope_0, slope_p, slope_p2, slope_p3, slope_n, slope_pn) = popt
    print(popt)

    # Plot main figure with pooled fit overlaid
    plt.figure()
    for ni in Ks:
        color = None
        for p, ls in ((0.5, ':'), (0.75, '-.'), (0.95, '--'), (0.975, '--'), (0.99, '-')):
            k_values = np.exp(np.linspace(0, np.log(int(100 * ni * ni * (1 - p))), 40)).astype(int)
            probabilities = monomodal_probabilities(ni, k_values, p)
            pfloor = scipy.stats.binom.pmf(0, ni, p) + scipy.stats.binom.pmf(ni, ni, p)
            probs = np.clip(np.array((probabilities - pfloor) / (1 - pfloor), dtype=float), 0.0001, 1.0 - 0.0001)

            l, = plt.plot(k_values / ni / ni / min(p, 1 - p), probs,
                          label=ni if ls == '-' else None, ls=ls, color=color)
            if color is None:
                color = l.get_color()

            yhat = combined_model(
                (k_values.astype(float),
                 np.full_like(k_values, float(ni), dtype=float),
                 np.full_like(k_values, float(p), dtype=float)),
                const_0, const_p, const_n, const_pn,
                slope_0, slope_p, slope_p2, slope_p3, slope_n, slope_pn,
            )
            xviz = k_values / ni / ni / min(p, 1 - p)
            plt.plot(xviz, yhat, ls=ls, color=color, linewidth=3, alpha=0.2)

    plt.xlabel('Iteration / K^2 / (1 - p)')
    plt.ylabel('Probability of mode collapse')
    plt.xscale('log')
    plt.xlim(1. / 20 * 2, 2 * 20)
    plt.legend(title='K')
    plt.tight_layout()
    plt.savefig('modecollapseevol_with_fit.pdf')
    plt.close()

    # Helper functions from pooled parameters for overlay plots
    def param_intercept(one_minus_p, ni):
        log1mp = np.log(one_minus_p)
        logn = np.log(ni)
        cross = log1mp * logn
        return const_0 + const_p * log1mp + const_n * logn + const_pn * cross

    def param_slope(one_minus_p, ni):
        log1mp = np.log(one_minus_p)
        logn = np.log(ni)
        cross = log1mp * logn
        logslopem1 = slope_0 + log1mp * np.exp(slope_p + log1mp * slope_p2 + log1mp**2 * slope_p3 + slope_n * logn + slope_pn * cross)
        slope = np.exp(logslopem1) + 1
        return slope

    # Slopes (slope-1 vs 1-p) with parametric overlay
    plt.figure()
    for ni in sorted(slopes_df['ni'].unique()):
        sub = slopes_df[slopes_df['ni'] == ni].sort_values('one_minus_p')
        xdata = sub['one_minus_p'].values
        l, = plt.plot(np.log10(xdata), np.log10(sub['slope'] - 1.0), marker='o', linestyle='none', label=f'ni={ni}')
        grid = np.geomspace(max(xdata.min(), 1e-6), xdata.max(), 200)
        yfit = param_slope(grid, ni) - 1.0
        plt.plot(np.log10(grid), np.log10(yfit), color=l.get_color())
    plt.xlabel('log(1 - p)')
    plt.ylabel('log(Slope - 1)')
    #plt.xscale('log')
    #plt.yscale('log')
    plt.legend(title='K')
    plt.tight_layout()
    plt.savefig('slopes_vs_1mp.pdf')
    plt.close()

    # Intercept vs 1-p with parametric overlay
    plt.figure()
    for ni in sorted(slopes_df['ni'].unique()):
        sub = slopes_df[slopes_df['ni'] == ni].sort_values('one_minus_p')
        xdata = sub['one_minus_p'].values
        l, = plt.plot(xdata, sub['intercept'], marker='o', linestyle='none', label=f'ni={ni}')
        grid = np.geomspace(max(xdata.min(), 1e-6), xdata.max(), 200)
        yfit = param_intercept(grid, ni)
        plt.plot(grid, yfit, color=l.get_color())
    plt.xlabel('1 - p')
    plt.ylabel('Intercept')
    plt.xscale('log')
    plt.legend(title='K')
    plt.tight_layout()
    plt.savefig('const_vs_1mp.pdf')
    plt.close()

