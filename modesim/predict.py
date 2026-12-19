"""Predictions for mode die-out, from arXiv:2606.22929.

* :func:`pevol_two_mode` - exact numerical evaluation of the paper's
  Markov chain (Eqs. 1-7): symmetric lazy random walk on {0..K} with
  Binomial(K, p) initial state; P_evol(t) = (P_c(t) - P_c(0))/(1 - P_c(0))
  is the probability that either mode has died by iteration t,
  conditioned on both modes being populated at t=0.

* :func:`pevol_m_urn` - Monte Carlo of the neutral Moran urn with M
  alleles (the natural generalization the paper's mechanism implies for
  M equal modes): each step removes one allele-proportional individual
  and reproduces one allele-proportional individual. Returns the
  probability that any of the M modes is lost by iteration t,
  conditioned on all being populated at t=0.

* :func:`pevol_specific_mode` - the two-mode formula applied to a single
  mode of fractional mass p against "the rest" (exact for the marginal
  of one mode's occupancy in the M-allele urn, since its transition
  probabilities are the same symmetric walk).
"""

import os
import numpy as np
from scipy import stats
from joblib import Memory

# memoize the deterministic formula evaluations (transition-matrix
# powers and urn Monte Carlo are pure functions of their arguments);
# the simulations themselves are memoized per-run as npz files instead
MEM = Memory(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'joblib_data'), verbose=0)


@MEM.cache
def transition_matrix(K):
    """Symmetric lazy walk transition matrix of the paper (Eqs. 2-4)."""
    T = np.zeros((K + 1, K + 1))
    for i in range(K + 1):
        T[i, i] = (i / K) ** 2 + (1 - i / K) ** 2
        if i + 1 <= K:
            T[i, i + 1] = (1 - i / K) * (i / K)
        if i - 1 >= 0:
            T[i, i - 1] = (i / K) * (1 - i / K)
    return T


@MEM.cache
def pevol_two_mode(K, ts, p=0.5):
    """Exact P_evol(t) for two modes, at iteration counts ts (array)."""
    ts = np.asarray(ts)
    T = transition_matrix(K)
    v0 = stats.binom.pmf(np.arange(K + 1), K, p)
    P_c0 = v0[0] + v0[K]
    out = np.empty(len(ts))
    v = v0.copy()
    t_prev = 0
    for t in np.sort(ts):
        for _ in range(int(t - t_prev)):
            v = v @ T
        t_prev = t
        P_c = v[0] + v[K]
        out[ts == t] = (P_c - P_c0) / (1 - P_c0)
    return out


@MEM.cache
def pevol_specific_mode(K, ts, p):
    """P(a specific mode with prior mass p dies by t | alive at t=0).

    Exact for the M-allele urn: the marginal occupancy chain of one mode
    has the same transition probabilities as the two-mode walk.
    """
    return pevol_two_mode(K, ts, p)


@MEM.cache
def pevol_shifted(K, t_conn, s_grid, p=0.5):
    """Unified formula including the connected phase.

    In a real run the occupancy walk starts at iteration 0 (live points
    drawn from the prior: X_0 ~ Binomial(K, p)), and the modes separate
    only after t_conn iterations. During the connected phase the
    measured transition rates are the paper's walk rates (gamma ~ 1),
    so the occupancy at window entry is distributed as the paper's walk
    evolved t_conn steps. The collapse probability conditioned on both
    modes being alive at entry is therefore the paper's P_c shifted in
    time:

        P_lose(s) = (P_c(t_conn + s) - P_c(t_conn)) / (1 - P_c(t_conn))

    The entry distribution is over-dispersed by the connected phase:
    Var(X_entry) ~ K p(1-p) + t_conn * 2<p(1-p)>, truncated by the
    survival conditioning.
    """
    s_grid = np.asarray(s_grid)
    T = transition_matrix(K)
    v0 = stats.binom.pmf(np.arange(K + 1), K, p)
    v = v0.copy()
    for _ in range(int(t_conn)):
        v = v @ T
    P_c_entry = v[0] + v[K]
    out = np.empty(len(s_grid))
    j = 0
    t_prev = int(t_conn)
    for si, s in enumerate(np.sort(s_grid)):
        for _ in range(int(s) - j):
            v = v @ T
        j = int(s)
        P_c = v[0] + v[K]
        out[s_grid == s] = (P_c - P_c_entry) / (1 - P_c_entry)
    return out


def entry_distribution_model(K, t_conn, p=0.5):
    """Model occupancy distribution at window entry (evolved + truncated).

    Returns (states, probabilities) over 0..K: the paper's walk evolved
    t_conn steps from Binomial(K, p), conditioned on being alive
    (states 0 and K removed, renormalised).
    """
    T = transition_matrix(K)
    v = stats.binom.pmf(np.arange(K + 1), K, p).astype(float)
    for _ in range(int(t_conn)):
        v = v @ T
    v = v.copy()
    v[0] = 0
    v[K] = 0
    return np.arange(K + 1), v / v.sum()


@MEM.cache
def two_phase_matrix(K, gamma):
    """Occupancy walk matrix with move rates scaled by gamma.

    P(Delta i = +/-1) = gamma * (i/K)(1 - i/K); used for the connected
    phase, where replacements are volume-proportional rather than
    seed-inherited early in the run (restoring), suppressing the
    diffusion relative to the paper's walk (gamma < 1).
    """
    T = np.zeros((K + 1, K + 1))
    for i in range(K + 1):
        f = gamma * (i / K) * (1 - i / K)
        T[i, i] = 1 - 2 * f
        if i + 1 <= K:
            T[i, i + 1] = f
        if i - 1 >= 0:
            T[i, i - 1] = f
    T[0, 0] = T[K, K] = 1.0
    return T


def pevol_two_phase(K, t_conn, s_grid, p=0.5, gamma_conn=1.0, T_sep=None):
    """Two-phase formula: connected phase + separated phase.

    The occupancy starts at Binomial(K, p) at iteration 0 and evolves
    for t_conn iterations with move rates scaled by gamma_conn (the
    connected phase; gamma_conn < 1 because early replacements are
    volume-proportional). The modes then separate; the separated phase
    uses the paper's walk rates (T_sep=None) or a measured empirical
    chain (T_sep). Returns P_lose(s), conditioned on both modes being
    alive at entry.
    """
    s_grid = np.asarray(s_grid)
    Tc = two_phase_matrix(K, gamma_conn)
    if T_sep is None:
        T_sep = transition_matrix(K)
    v = stats.binom.pmf(np.arange(K + 1), K, p).astype(float)
    for _ in range(int(t_conn)):
        v = v @ Tc
    P_c_entry = v[0] + v[K]
    out = np.empty(len(s_grid))
    j = 0
    for si, s in enumerate(np.sort(s_grid)):
        for _ in range(int(s) - j):
            v = v @ T_sep
        j = int(s)
        P_c = v[0] + v[K]
        out[s_grid == s] = (P_c - P_c_entry) / (1 - P_c_entry)
    return out


@MEM.cache
def pevol_m_urn(K, M, ts, p=None, nreps=200000, seed=0, chunk=50000,
                init_states=None):
    """Monte Carlo P(any of M modes lost by t) for the neutral urn.

    States are occupancy count vectors (M alleles). Each step: one
    individual dies, drawn allele-proportional; one individual
    reproduces, drawn allele-proportional, independently.

    init_states: optional array of initial occupancy vectors; if given,
    initial states are drawn from it (with replacement) instead of the
    multinomial(K, p) prior.
    """
    ts = np.unique(np.asarray(ts, dtype=int))
    if p is None:
        p = np.full(M, 1.0 / M)
    p = np.broadcast_to(np.asarray(p, dtype=float), (M,))
    rng = np.random.RandomState(seed)
    nreps_done = 0
    # first time any count hits 0, per replicate; -1 if never within t_max
    t_max = ts.max()
    lost_at = np.full(chunk, -1, dtype=np.int64)
    all_lost = []
    while nreps_done < nreps:
        R = min(chunk, nreps - nreps_done)
        if init_states is not None:
            take = rng.randint(len(init_states), size=R)
            counts = init_states[take].astype(np.int64).copy()
        else:
            counts = rng.multinomial(K, p, size=R).astype(np.int64)
        lost = np.full(R, -1, dtype=np.int64)
        for t in range(t_max + 1):
            alive = lost < 0
            if not alive.any():
                break
            idx = np.where(alive)[0]
            c = counts[idx]
            # die: allele-proportional; reproduce: allele-proportional
            cum = np.cumsum(c, axis=1).astype(float)
            cum /= cum[:, -1:]
            u1 = rng.uniform(size=(len(idx), 1))
            die = (u1 > cum).sum(axis=1)
            u2 = rng.uniform(size=(len(idx), 1))
            rep = (u2 > cum).sum(axis=1)
            c[np.arange(len(idx)), die] -= 1
            c[np.arange(len(idx)), rep] += 1
            counts[idx] = c
            newly = (counts[idx] == 0).any(axis=1)
            lost[idx[newly]] = t
        all_lost.append(lost)
        nreps_done += R
    lost = np.concatenate(all_lost)[:nreps]
    # conditional on all alive at t=0
    init_alive = lost != 0
    out = np.empty(len(ts))
    for j, t in enumerate(ts):
        at_risk = init_alive & ((lost <= t) | (lost < 0) | (lost > t))
        # at risk at t: not lost before or at t... standard: event by t
        # among those alive at t=0 (lost==0 excluded as initial collapse)
        ev = init_alive & (lost >= 1) & (lost <= t)
        out[j] = ev.sum() / init_alive.sum()
    return out


def natural_termination_t(ndim, w_entry, K, frac_remain=0.01):
    """Iteration at which a run with frac_remain termination would stop.

    The remaining evidence at depth w below the peak is
    P(chi2_ndim <= 2w) per normalized component, so the run stops when
    that fraction falls below frac_remain; converting depth to
    iterations via the volume shrinkage X ~ w^(ndim/2).
    """
    from scipy import stats as st
    w_nat = st.chi2.ppf(frac_remain, ndim) / 2.0
    if w_nat >= w_entry:
        return 0
    return (ndim / 2.0) * np.log(w_entry / w_nat) * K
