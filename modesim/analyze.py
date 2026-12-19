"""All analyses: collapse curves, ratio-conditioned panels, the
single-plane collapse, the margin mechanism study, and the eggbox
comparison. Run one or more:

    python analyze.py curves conditioned plane margin eggbox all
    python analyze.py plane --ns-tag _perf --config perfect

Run dirs are selected via NS_TAG (empty = slice4 baseline, _ns8, _ns32,
_perf); output names via CONFIG (slice4/slice8/slice32/perfect, default
follows NS_TAG).
"""

import argparse
import glob
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

from problems import MGaussians, Eggbox  # noqa: E402
import predict  # noqa: E402

RESULTS = os.path.join(HERE, 'results')
RUNS = os.path.join(RESULTS, 'runs')

NS_TAG = os.environ.get('NS_TAG', '')
CONFIG = os.environ.get('CONFIG') or {
    '': 'slice4', '_ns8': 'slice8', '_ns32': 'slice32',
    '_perf': 'perfect'}.get(NS_TAG, NS_TAG.strip('_'))

X_TABLE = (0.1, 0.3, 1.0, 3.0)


def cell_dir(M, K, ndim):
    if NS_TAG:
        return 'M%d_K%04d_nd%d' % (M, K, ndim) + NS_TAG
    return 'M%d_K%04d' % (M, K) + ('' if ndim == 8 else '_nd%d' % ndim)


def load_cell(M, K, ndim=8, sigma=0.02, d=0.4):
    """Load runs of one cell; return list of dicts with window data.

    Runs are truncated at the last replacement with the full K live
    points (terminal plateaus at the numerical tail reduce nlive; those
    rows are dropped and the run is censored there).
    """
    problem = MGaussians(ndim=ndim, M=M, sigma=sigma, d=d)
    p = 1.0 / M
    subdir = cell_dir(M, K, ndim)
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        full = np.where(counts.sum(axis=1) == K)[0]
        if len(full) == 0:
            out.append(dict(skip='no-fixed-K'))
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        entry = np.where(Lmin > problem.L_entry)[0]
        if len(entry) == 0:
            out.append(dict(skip='no-entry'))
            continue
        e = entry[0]
        cw = counts[e:]
        dead = (cw == 0).any(axis=1)
        s_coll = int(np.where(dead)[0][0]) if dead.any() else None
        out.append(dict(
            K=int(run['K']), seed=int(run['seed']),
            s_coll=s_coll, W=len(cw),
            entry_counts=cw[0].copy(),
            e_entry=int(e),
            ladder_len=len(Lmin), niter=int(run['niter']),
        ))
    return out, problem


def km_curve(runs, sgrid):
    """Kaplan-Meier estimate of P(mode lost by window-time s) + bootstrap 1sigma.

    Runs contribute observed states at window-times 0..W-1. A collapse is
    observed if s_coll <= W-1; otherwise the run is censored at W-1.
    Runs whose entry state already has a dead mode are excluded
    (conditioning on both modes populated at t=0, as P_evol does).
    """
    ev = [(r['s_coll'], r['W']) for r in runs
          if not isinstance(r.get('skip'), str)
          and r['W'] > 0 and r['s_coll'] != 0]
    n_cond = len(ev)
    sc_arr = np.array([s if s is not None else 10 ** 9 for s, W in ev])
    W_arr = np.array([W for s, W in ev], dtype=float)
    sc_col = np.sort(sc_arr[sc_arr < 10 ** 8])
    W_cen = np.sort(W_arr[sc_arr >= 10 ** 8])
    smax = int(sgrid.max())

    def km(sub_sc, sub_W):
        surv = np.ones(smax + 2)
        s = 1.0
        col = np.sort(sub_sc[sub_sc < 10 ** 8])
        cen = np.sort(sub_W[sub_sc >= 10 ** 8])
        died_hist = np.bincount(
            sub_sc[sub_sc < 10 ** 8].astype(int), minlength=smax + 2)
        ncol, ncen = len(col), len(cen)
        for j in range(smax + 1):
            at_risk = (ncen - np.searchsorted(cen, j + 0.5)
                       + ncol - np.searchsorted(col, j - 0.5))
            died = died_hist[j] if j < len(died_hist) else 0
            if at_risk > 0 and died > 0:
                s *= 1 - died / at_risk
            surv[j] = s
        return 1 - surv

    point = km(sc_arr, W_arr)[sgrid]
    rng = np.random.RandomState(42)
    boots = np.empty((200, len(sgrid)))
    for b in range(200):
        idx = rng.randint(len(ev), size=len(ev))
        boots[b] = km(sc_arr[idx], W_arr[idx])[sgrid]
    lo = np.percentile(boots, 16, axis=0)
    hi = np.percentile(boots, 84, axis=0)
    return point, lo, hi, n_cond


def value_at_x(point, lo, hi, K, M, xs, s_max_obs):
    """Read the curve at x = s*M/K^2 (nearest grid s); None if censored."""
    p = 1.0 / M
    out = []
    for x in xs:
        s = int(round(x * K ** 2 * p))
        if s > s_max_obs:
            out.append(None)
        else:
            s = min(s, len(point) - 1)
            out.append((point[s], lo[s], hi[s]))
    return out


def entry_distribution(runs, M, K):
    """Pooled occupancy vector(s) at window entry, excluding dead-at-entry."""
    i0s = []
    vecs = []
    for r in runs:
        if isinstance(r.get('skip'), str) or r['W'] == 0 or r['s_coll'] == 0:
            continue
        ec = r['entry_counts']
        i0s.append(int(ec[0]))
        vecs.append(ec)
    return np.array(i0s), np.array(vecs)


def model_from_entry_states(i0s, K, sgrid, p=0.5, T=None):
    """P_lose(s) for a walk started from empirical entry states.

    Evolves the pooled empirical entry-state histogram through a
    transition matrix (the paper's by default; pass T for the empirical
    chain), with absorbing states 0 and K.
    """
    if T is None:
        T = predict.transition_matrix(K)
    h = np.bincount(i0s, minlength=K + 1).astype(float)
    h[0] = 0
    h[K] = 0
    v = h / h.sum()
    out = np.empty(len(sgrid))
    j = 0
    for si, s in enumerate(sgrid):
        while j < s:
            v = v @ T
            j += 1
        out[si] = v[0] + v[K]
    return out


def empirical_chain_matrix(M, K, problem, ndim=8, mintime=30):
    """Empirical occupancy transition matrix from pooled window traces.

    Returns T_emp with P(down), P(stay), P(up) measured per occupancy
    state (absorbing 0 and K), or None if not enough data.
    """
    subdir = cell_dir(M, K, ndim)
    C = np.zeros((K + 1, 3))
    for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        if counts.shape[1] != 2:
            continue
        full = np.where(counts.sum(axis=1) == K)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        e = np.where(Lmin > problem.L_entry)[0]
        if len(e) == 0:
            continue
        i = counts[int(e[0]):, 0].astype(int)
        di = np.diff(i)
        for t in range(len(di)):
            C[int(i[t]), int(di[t]) + 1] += 1
    if C.sum() == 0:
        return None
    T = np.zeros((K + 1, K + 1))
    for i in range(K + 1):
        n = C[i].sum()
        if i == 0 or i == K:
            T[i, i] = 1.0
        elif n >= mintime:
            T[i, i - 1], T[i, i], T[i, i + 1] = C[i] / n
        else:
            # fall back to the urn rates for unvisited states
            f = (i / K) * (1 - i / K)
            T[i, i - 1] = T[i, i + 1] = f
            T[i, i] = 1 - 2 * f
    return T


def pooled_transitions(M, K, problem, ndim=8, by_level=False):
    """Pooled replacement/removal mode probabilities in the window.

    by_level=False: marginals P(new in 0 | i), P(removed in 0 | i)
    binned by occupancy, plus the joint P(new in 0 | removed in 0) vs
    independence (drift bias vs diffusion change).
    by_level=True: binned by depth w = C - Lmin below the peak; shows
    the same-mode replacement probability and move rate as a function
    of separation (the mode crossing concentrates near the saddle);
    conditioned on both modes being alive.
    """
    subdir = cell_dir(M, K, ndim)
    if not by_level:
        i0_parts, n0_parts, r0_parts = [], [], []
        for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
            run = np.load(path)
            Lmin = run['Lmin']
            counts = run['counts']
            if counts.shape[1] != M:
                continue
            full = np.where(counts.sum(axis=1) == K)[0]
            if len(full) == 0:
                continue
            nmax = full[-1] + 1
            Lmin = Lmin[:nmax]
            counts = counts[:nmax]
            entry = np.where(Lmin > problem.L_entry)[0]
            if len(entry) == 0:
                continue
            e = entry[0]
            cw = counts[e:]
            nm = run['new_mode'][e:e + len(cw)]
            n0 = (nm[:-1] == 0).astype(int)
            delta = cw[1:] - cw[:-1]
            rem0 = n0 - delta[:, 0]
            i0_parts.append(cw[:-1, 0])
            n0_parts.append(n0)
            r0_parts.append(rem0)
        if not i0_parts:
            return []
        all_i0 = np.concatenate(i0_parts)
        all_n0 = np.concatenate(n0_parts)
        all_r0 = np.concatenate(r0_parts)
        n_remove0 = int((all_r0 == 0).sum())
        n_remove1 = int((all_r0 == 1).sum())
        n_remove0_new0 = int(((all_r0 == 0) & (all_n0 == 1)).sum())
        n_remove1_new0 = int(((all_r0 == 1) & (all_n0 == 1)).sum())
        rows = []
        bins = np.linspace(0, K, 9).astype(int)
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (all_i0 >= lo) & (all_i0 < hi)
            if m.sum() >= 30:
                rows.append((M, K, '%2d-%2d' % (lo, hi), int(m.sum()),
                             round(float(all_n0[m].mean()), 4),
                             round(float(all_i0[m].mean()) / K, 4),
                             round(float(all_r0[m].mean()), 4)))
        ip_K = all_i0.mean() / K
        rows.append((M, K, 'JOINT', int(len(all_i0)),
                     round(n_remove0_new0 / max(n_remove0, 1), 4),
                     round(ip_K, 4),
                     round(n_remove1_new0 / max(n_remove1, 1), 4)))
        return rows
    # level-binned: same-mode replacement rate and move rate vs depth
    parts = []
    for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        if counts.shape[1] != M:
            continue
        full = np.where(counts.sum(axis=1) == K)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        entry = np.where(Lmin > problem.L_entry)[0]
        if len(entry) == 0:
            continue
        e = entry[0]
        cw = counts[e:]
        nm = run['new_mode'][e:e + len(cw)]
        n0 = (nm[:-1] == 0).astype(int)
        delta = cw[1:] - cw[:-1]
        rem0 = n0 - delta[:, 0]
        w = problem.C - Lmin[e:-1]
        same = (rem0 == n0).astype(int)
        move = (delta[:, 0] != 0).astype(int)
        parts.append((w, same, move, cw[:-1, 0]))
    if not parts:
        return []
    w = np.concatenate([p[0] for p in parts])
    same = np.concatenate([p[1] for p in parts])
    move = np.concatenate([p[2] for p in parts])
    i0 = np.concatenate([p[3] for p in parts])
    alive = (i0 > 0) & (i0 < K)
    w, same, move, i0 = w[alive], same[alive], move[alive], i0[alive]
    rows = []
    wmax = w.max()
    for lo in np.geomspace(max(w.min(), 1e-3), wmax, 9)[:-1]:
        m = (w >= lo) & (w < lo * 2)
        if m.sum() >= 100:
            rows.append((M, K, 'w=%.3g' % lo, int(m.sum()),
                         round(float(same[m].mean()), 4),
                         round(float(i0[m].mean()) / K, 4),
                         round(float(move[m].mean()), 4)))
    return rows


def process_cell(M, K, ndim, ax, color, show_chain, summary, mech,
                 sigma=0.02, d=0.4):
    """Load, analyze and plot one (M, K, ndim) cell. Returns problem."""
    runs, problem = load_cell(M, K, ndim=ndim, sigma=sigma, d=d)
    skipped = sum(1 for r in runs if isinstance(r.get('skip'), str))
    runs = [r for r in runs if not isinstance(r.get('skip'), str)]
    if len(runs) == 0:
        return problem
    p = 1.0 / M
    sgrid = np.arange(0, max(r['W'] for r in runs))
    s_max_obs = max(r['W'] for r in runs) - 1
    point, lo, hi, n_cond = km_curve(runs, sgrid)

    # measured entry time (iterations before the window) and entry spread
    t_entry = int(np.mean([r['e_entry'] for r in runs]))
    i0s, _ = entry_distribution(runs, M, K)
    sigma_entry = float(np.std(i0s)) if len(i0s) else np.nan
    # variance-matched connected-phase move-rate factor
    with np.errstate(invalid='ignore'):
        gamma_eff = (sigma_entry ** 2 - K * p * (1 - p)) / \
            (2 * max(t_entry, 1) * p * (1 - p))
    gamma_eff = float(np.clip(gamma_eff, 0.02, 1.0)) \
        if np.isfinite(gamma_eff) else 1.0

    # predictions
    s_pred = np.unique(np.geomspace(1, max(2, sgrid.max()), 120).astype(int))
    pred = predict.pevol_two_mode(K, s_pred, p)
    if M == 2:
        # for two modes the per-mode and any-mode events coincide
        pred_urn = None
    else:
        # any-of-M event: neutral urn MC from Binomial(K, p) start
        pred_urn = predict.pevol_m_urn(K, M, s_pred, p, nreps=10000,
                                       chunk=10000)
    pred_c = predict.pevol_two_phase(
        K, t_entry, s_pred, p, gamma_conn=gamma_eff)
    T_emp = empirical_chain_matrix(M, K, problem, ndim=ndim) if M == 2 \
        else None
    pred_e = None
    if T_emp is not None:
        pred_e = model_from_entry_states(i0s, K, s_pred, p, T=T_emp)

    x = s_pred * M / K ** 2
    lbl = 'K=%d' % K
    if pred_urn is not None:
        ax.plot(x, pred_urn, color=color, lw=1.6,
                label='urn any-of-%d %s' % (M, lbl))
    ax.plot(x, pred, color=color, lw=1.0, ls='-.',
            label='per-mode formula ' + lbl)
    ax.plot(x, pred_c, color=color, lw=1.2, ls='--',
            label='two-phase ' + lbl)
    if pred_e is not None and show_chain:
        ax.plot(x, pred_e, color=color, lw=1.0, ls=':',
                label='empirical chain ' + lbl)
    xe = sgrid * M / K ** 2
    vis = sgrid <= s_max_obs
    step = max(1, vis.sum() // 22)
    ax.errorbar(xe[vis][::step], point[vis][::step],
                yerr=[point[vis][::step] - lo[vis][::step],
                      hi[vis][::step] - point[vis][::step]],
                fmt='o', ms=3.5, color=color,
                label='simulation ' + lbl + ' (N=%d)' % n_cond)

    # natural termination marker (Gaussian problems only)
    if hasattr(problem, 'w_saddle'):
        w_entry = problem.w_saddle * 4.0 / 9.0
        t_nat = predict.natural_termination_t(problem.ndim, w_entry, K)
        ax.axvline(t_nat * M / K ** 2, color=color, lw=0.8, ls=':')

    vals = value_at_x(point, lo, hi, K, M, X_TABLE, s_max_obs)
    for xq, val in zip(X_TABLE, vals):
        pv = float(np.interp(xq, x, pred))
        pvc = float(np.interp(xq, x, pred_c))
        pve = float(np.interp(xq, x, pred_e)) if pred_e is not None \
            else np.nan
        summary.append((M, K, ndim, xq, val, pv, pvc, pve,
                        s_max_obs * M / K ** 2))
    summary.append((M, K, ndim, -1, skipped, len(runs),
                    np.nan, np.nan, np.nan))
    summary.append((M, K, ndim, -2, float(np.mean(i0s)) if len(i0s) else np.nan,
                    sigma_entry, float(np.sqrt(K * p * (1 - p))),
                    gamma_eff, t_entry))

    trans = pooled_transitions(M, K, problem, ndim=ndim)
    mech.extend(trans)
    for row in pooled_transitions(M, K, problem, ndim=ndim, by_level=True):
        mech.append((row[0], row[1], 'LVL ' + row[2]) + row[3:])
    return problem


def load_pairs(M, K, ndim, sigma=0.02, d=0.4):
    """(run, mode) pairs with entry ratio and death time in the window."""
    problem = MGaussians(ndim=ndim, M=M, sigma=sigma, d=d)
    subdir = cell_dir(M, K, ndim)
    runs = []
    for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        Krun = int(counts[0].sum())
        full = np.where(counts.sum(axis=1) == Krun)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        entry = np.where(Lmin > problem.L_entry)[0]
        if len(entry) == 0:
            continue
        e = int(entry[0])
        cw = counts[e:]
        runs.append((run['seed'], cw, len(cw)))
    pairs = []  # (seed, mode, j, s_coll, W)
    for seed, cw, W in runs:
        for m in range(M):
            j = int(cw[0, m])
            if j == 0:
                continue  # dead at entry: excluded (conditioning)
            dead = np.where(cw[:, m] == 0)[0]
            s_coll = int(dead[0]) if len(dead) else None
            pairs.append((seed, m, j, s_coll, W))
    return problem, pairs


def km_curve_pairs(pairs, sgrid, K):
    """KM of P(mode dies by s) over pairs; bootstrap over runs."""
    ev = [(s, W) for (_, _, j, s, W) in pairs if s is not None or W > 0]
    # exclude pairs already dead at entry (j=0 removed by caller); keep
    sc = np.array([s if s is not None else 10 ** 9 for _, _, _, s, W
                   in pairs])
    Ws = np.array([W for _, _, _, s, W in pairs], dtype=float)
    seeds = np.array([seed for seed, _, _, _, _ in pairs])
    smax = int(sgrid.max())

    def km(sub_sc, sub_W):
        surv = np.ones(smax + 2)
        s = 1.0
        col = np.sort(sub_sc[sub_sc < 10 ** 8])
        cen = np.sort(sub_W[sub_sc >= 10 ** 8])
        hist = np.bincount(sub_sc[sub_sc < 10 ** 8].astype(int),
                           minlength=smax + 2)
        ncol, ncen = len(col), len(cen)
        for j in range(smax + 1):
            at_risk = (ncen - np.searchsorted(cen, j + 0.5)
                       + ncol - np.searchsorted(col, j - 0.5))
            died = hist[j] if j < len(hist) else 0
            if at_risk > 0 and died > 0:
                s *= 1 - died / at_risk
            surv[j] = s
        return 1 - surv

    point = km(sc, Ws)[sgrid]
    rng = np.random.RandomState(42)
    useeds = np.unique(seeds)
    boots = np.empty((200, len(sgrid)))
    for b in range(200):
        take_seeds = rng.choice(useeds, size=len(useeds), replace=True)
        idx = np.concatenate([np.where(seeds == s)[0] for s in take_seeds])
        boots[b] = km(sc[idx], Ws[idx])[sgrid]
    return point, np.percentile(boots, 16, axis=0), \
        np.percentile(boots, 84, axis=0)


def model_curve(pairs, K, sgrid, T=None):
    """Transition-matrix prediction from the observed initial histogram."""
    if T is None:
        T = predict.transition_matrix(K)
    h = np.bincount([j for (_, _, j, _, _) in pairs], minlength=K + 1) \
        .astype(float)
    v = h / h.sum()
    out = np.empty(len(sgrid))
    step = 0
    for si, s in enumerate(sgrid):
        while step < s:
            v = v @ T
            step += 1
        out[si] = v[0]  # specific-mode death: state 0 only
    return out


def bin_range_labels(edges):
    """Legend labels for the ratio bins: numeric i0/K ranges."""
    labs = []
    for bi in range(len(edges) - 1):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == 0:
            labs.append('$\\leq %.2f$' % hi)
        elif bi == len(edges) - 2:
            labs.append('$> %.2f$' % lo)
        else:
            labs.append('$%.2f\\!-\\!%.2f$' % (lo, hi))
    return labs


def mean_absorption_times(K, T=None):
    """Expected steps to absorption {0, K} from each state j (paper walk)."""
    if T is None:
        T = predict.transition_matrix(K)
    Q = T[1:K, 1:K]
    t = np.linalg.solve(np.eye(K - 1) - Q.T, np.ones(K - 1))
    out = np.zeros(K + 1)
    out[1:K] = t
    return out


def collect_pooled(grids, configs):
    """Pooled curves per (config, M, ndim, ratio bin).

    Returns pooled[(config, M, ndim, bi)] = list of per-K dicts with
    the normalized time x, the KM and model curves, and the pair count.
    """
    pooled = {}
    for (M, ndim), gr in sorted(grids.items()):
        for ns_tag, config, label, color in configs:
            if config == 'slice8' and ndim != 2:
                continue
            if config == 'slice32' and ndim != 8:
                continue
            for K in gr['Ks']:
                global NS_TAG
                NS_TAG = ns_tag
                problem, pairs = load_pairs(M, K, ndim)
                if len(pairs) < 60:
                    continue
                k_abs = mean_absorption_times(K)
                edges = gr['edges']
                for bi in range(len(edges) - 1):
                    lo, hi = edges[bi], edges[bi + 1]
                    sel = [p for p in pairs
                           if lo < p[2] / K <= hi and 0 < p[2] < K]
                    if len(sel) < 40:
                        continue
                    sgrid = np.arange(0, max(W for _, _, _, _, W in sel))
                    point, plo, phi = km_curve_pairs(sel, sgrid, K)
                    mod = model_curve(sel, K, sgrid)
                    h = np.bincount([p[2] for p in sel],
                                    minlength=K + 1).astype(float)
                    h[0] = 0
                    h[K] = 0
                    k_bar = (h * k_abs).sum() / h.sum()
                    x = sgrid * M / K ** 2
                    pooled.setdefault((config, M, ndim, bi), []).append(
                        dict(x=x, km=point, mod=mod, w=len(sel), K=K,
                             k_bar=k_bar, ratio=0.5 * (lo + hi)))
    return pooled


def average_curves(curves, ngrid=80):
    """Average rescaled KM/model curves across K on a common x grid.

    x = s*M/K^2; each curve is interpolated onto the common log-spaced
    grid and averaged weighted by its (run, mode) pair count. Returns
    (x_common, km_avg, mod_avg, coverage) where coverage is the number
    of K curves contributing at each x.
    """
    x_max = max(c['x'].max() for c in curves if len(c['x']))
    x_min = min(c['x'].min() for c in curves if len(c['x']))
    x_common = np.geomspace(max(x_min, 1e-3), max(x_max, 1e-2), ngrid)
    kms, mods, ws = [], [], []
    for c in curves:
        kms.append(np.interp(x_common, c['x'], c['km'],
                             left=np.nan, right=np.nan))
        mods.append(np.interp(x_common, c['x'], c['mod'],
                              left=np.nan, right=np.nan))
        ws.append(np.full(ngrid, c['w']))
    kms = np.array(kms)
    mods = np.array(mods)
    ws = np.array(ws)
    ok = np.isfinite(kms) & np.isfinite(mods)
    w_ok = np.where(ok, ws, 0.0)
    tot = w_ok.sum(axis=0)
    km_avg = np.nansum(np.where(ok, kms * w_ok, 0), axis=0) / np.maximum(tot, 1)
    mod_avg = np.nansum(np.where(ok, mods * w_ok, 0), axis=0) / np.maximum(tot, 1)
    km_avg[tot == 0] = np.nan
    mod_avg[tot == 0] = np.nan
    return x_common, km_avg, mod_avg, tot


BIN_LW = [0.3, 1.2, 2.2, 3.6]  # thicker line = higher initial ratio

CONFIG_STYLE = {
    'perfect': dict(color='k', label='exact per-mode'),
    'slice4': dict(color='C0', label='slice nsteps=4'),
    'slice8': dict(color='C3', label='slice nsteps=8'),
    'slice32': dict(color='C4', label='slice nsteps=32'),
}


def fresh_depth_fractions(ndim, K, subdir):
    C = -0.5 * ndim * np.log(2 * np.pi * 0.02 ** 2)
    fr = []
    for path in sorted(glob.glob(os.path.join(
            RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        nl = run['new_logl']
        counts = run['counts']
        full = np.where(counts.sum(axis=1) == K)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        e = np.where(Lmin[:nmax] > C - 50 * 4 / 9)[0]
        if len(e) == 0:
            continue
        e = int(e[0])
        n = min(len(Lmin[e:nmax]), len(nl[e:nmax]))
        w_t = (C - Lmin[e:nmax])[:n]
        w_new = (C - nl[e:nmax])[:n]
        ok = (w_t > 0) & (w_new >= 0) & (w_new <= w_t)
        fr.append(w_new[ok] / w_t[ok])
    if not fr:
        return np.array([np.nan])
    return np.concatenate(fr)


def removal_excess(M, K, ndim, imax_frac=0.1):
    """P(removed in m | i_m) / (i_m/K), per mode then averaged, per state.

    1.0 = fair (the paper's i/K removal rule); >1 = the age-ordered
    removal drain hitting small modes.
    """
    problem = MGaussians(ndim=ndim, M=M, sigma=0.02, d=0.4)
    subdir = cell_dir(M, K, ndim) if NS_TAG else \
        ('M%d_K%04d' % (M, K) + ('' if ndim == 8 else '_nd%d' % ndim) + NS_TAG)
    rem0 = np.zeros(K + 1)
    rem1 = np.zeros(K + 1)
    visits = np.zeros(K + 1)
    for path in sorted(glob.glob(os.path.join(RUNS, subdir, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        nm = run['new_mode']
        full = np.where(counts.sum(axis=1) == K)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        e = np.where(Lmin > problem.L_entry)[0]
        if len(e) == 0:
            continue
        e = int(e[0])
        cw = counts[e:]
        n0 = (nm[e:e + len(cw)] == 0).astype(int)
        delta = cw[1:] - cw[:-1]
        r0 = n0[:-1] - delta[:, 0]
        i0 = cw[:-1, 0]
        for t in range(len(delta)):
            i = int(i0[t])
            r = int(r0[t])
            rem0[i] += r
            rem1[i] += 1 - r
            visits[i] += 1
    rows = []
    for i in range(1, int(K * imax_frac) + 1):
        if visits[i] < 100:
            continue
        p0 = rem0[i] / visits[i]
        p1 = rem1[i] / visits[i]
        ratio0 = p0 / (i / float(K))
        ratio1 = p1 / ((K - i) / float(K))
        rows.append((i, ratio0, ratio1, 0.5 * (ratio0 + ratio1)))
    return rows


def classify(problem):
    cls = []
    for p in problem.peaks_theta:
        n = int(np.sum(p == 0) + np.sum(p == 10 * np.pi))
        cls.append({2: 'corner', 1: 'edge', 0: 'interior'}[n])
    return np.array(cls)


def load_eggbox(K, tag=''):
    problem = Eggbox()
    runs = []
    for path in sorted(glob.glob(os.path.join(
            RUNS, 'eggbox_K%04d' % K + NS_TAG, 'run*.npz'))):
        run = np.load(path)
        Lmin = run['Lmin']
        counts = run['counts']
        Krun = int(counts[0].sum())
        full = np.where(counts.sum(axis=1) == Krun)[0]
        if len(full) == 0:
            continue
        nmax = full[-1] + 1
        Lmin = Lmin[:nmax]
        counts = counts[:nmax]
        entry = np.where(Lmin > problem.L_entry)[0]
        if len(entry) == 0:
            continue
        e = int(entry[0])
        runs.append(dict(K=Krun, seed=int(run['seed']), e=e,
                         cw=counts[e:], W=len(counts) - e))
    return problem, runs


def km_any_lost(runs, sgrid):
    """KM estimate of P(any mode lost by s | all alive at entry)."""
    ev = []
    for r in runs:
        dead = (r['cw'] == 0).any(axis=1)
        idx = np.where(dead)[0]
        ev.append((int(idx[0]) if len(idx) else None, r['W']))
    ev = [(s, W) for s, W in ev if W > 0 and s != 0]
    n_cond = len(ev)
    if n_cond == 0:
        return None, None, None, 0
    sc = np.array([s if s is not None else 10 ** 9 for s, W in ev])
    Ws = np.array([W for s, W in ev], dtype=float)
    sc_col = np.sort(sc[sc < 10 ** 8])
    W_cen = np.sort(Ws[sc >= 10 ** 8])
    smax = int(sgrid.max())

    def km(sub_sc, sub_W):
        surv = np.ones(smax + 2)
        s = 1.0
        col = np.sort(sub_sc[sub_sc < 10 ** 8])
        cen = np.sort(sub_W[sub_sc >= 10 ** 8])
        hist = np.bincount(sub_sc[sub_sc < 10 ** 8].astype(int),
                           minlength=smax + 2)
        ncol, ncen = len(col), len(cen)
        for j in range(smax + 1):
            at_risk = (ncen - np.searchsorted(cen, j + 0.5)
                       + ncol - np.searchsorted(col, j - 0.5))
            died = hist[j] if j < len(hist) else 0
            if at_risk > 0 and died > 0:
                s *= 1 - died / at_risk
            surv[j] = s
        return 1 - surv

    point = km(sc, Ws)[sgrid]
    rng = np.random.RandomState(42)
    boots = np.empty((200, len(sgrid)))
    for b in range(200):
        idx = rng.randint(len(ev), size=len(ev))
        boots[b] = km(sc[idx], Ws[idx])[sgrid]
    return point, np.percentile(boots, 16, axis=0), \
        np.percentile(boots, 84, axis=0), n_cond


def urn_alive_trajectory(init_states, tmax, R=4000, seed=0):
    """Mean number of alive alleles over time, neutral urn MC."""
    rng = np.random.RandomState(seed)
    take = rng.randint(len(init_states), size=R)
    counts = init_states[take].astype(np.int64).copy()
    alive = np.empty(tmax + 1)
    for t in range(tmax + 1):
        alive[t] = (counts > 0).sum(axis=1).mean()
        if t < tmax:
            cum = np.cumsum(counts, axis=1).astype(float)
            cum /= cum[:, -1:]
            die = (rng.uniform(size=(R, 1)) > cum).sum(axis=1)
            rep = (rng.uniform(size=(R, 1)) > cum).sum(axis=1)
            counts[np.arange(R), die] -= 1
            counts[np.arange(R), rep] += 1
    return alive


def curves_main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summary = []
    mech = []

    # figure 1: 8-dim coarse grid (existing campaign)
    cells8 = [(2, 40), (2, 100), (2, 200), (4, 40), (4, 100), (4, 200)]
    colors8 = {40: 'C0', 100: 'C1', 200: 'C2'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, M in zip(axes, (2, 4)):
        for (M2, K) in cells8:
            if M2 != M:
                continue
            process_cell(M, K, 8, ax, colors8[K], True, summary, mech)
        ax.set_xscale('log')
        ax.set_xlabel(r'iterations in the separated regime / $(K^2 p)$,  $p=1/%d$' % M)
        ax.set_title('%d modes (8-dim)' % M)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=6)
    axes[0].set_ylabel(r'$P$(lose $\geq 1$ mode in the separated regime)')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'collapse_curves_%s_d8.pdf' % CONFIG))
    fig.savefig(os.path.join(RESULTS, 'collapse_curves_%s_d8.png' % CONFIG), dpi=110)
    plt.close(fig)

    # figure 2: 2-dim fine-K grid
    Ks2 = (10, 14, 20, 28, 40, 56, 80, 112)
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, M in zip(axes, (2, 4)):
        for i, K in enumerate(Ks2):
            color = cmap(0.08 + 0.84 * i / (len(Ks2) - 1))
            process_cell(M, K, 2, ax, color, False, summary, mech)
        ax.set_xscale('log')
        ax.set_xlabel(r'iterations in the separated regime / $(K^2 p)$,  $p=1/%d$' % M)
        ax.set_title('%d modes (2-dim, fine K)' % M)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=6)
    axes[0].set_ylabel(r'$P$(lose $\geq 1$ mode in the separated regime)')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'collapse_curves_%s_d2.pdf' % CONFIG))
    fig.savefig(os.path.join(RESULTS, 'collapse_curves_%s_d2.png' % CONFIG), dpi=110)
    plt.close(fig)

    with open(os.path.join(RESULTS, 'summary_%s.txt' % CONFIG), 'w') as f:
        f.write('M  K    nd  x      measured [16,84%%]   '
                'pred(Binom) pred(two-phase) pred(emp-chain)   [extras]\n')
        for (M, K, nd, xq, val, pv, pvc, pve, xcens) in summary:
            if xq == -1:
                f.write('M=%d K=%4d nd=%d  skipped=%s used=%d\n' % (
                    M, K, nd, val, pv))
            elif xq == -2:
                f.write('M=%d K=%4d nd=%d  entry occupancy: mean=%.2f '
                        'std=%.2f (Binomial std %.2f) gamma_eff=%.2f '
                        't_entry=%d\n' % (M, K, nd, val, pv, pvc, pve, xcens))
            elif val is None:
                f.write('%d %4d nd=%d %.2f  n/a (censored; window ends at '
                        'x=%.2f)\n' % (M, K, nd, xq, xcens))
            else:
                v, vl, vh = val
                f.write('%d %4d nd=%d %.2f  %.4f [%.4f, %.4f]  %.4f %.4f %.4f\n' % (
                    M, K, nd, xq, v, vl, vh, pv, pvc, pve))
    print('wrote', os.path.join(RESULTS, 'summary_%s.txt' % CONFIG))

    with open(os.path.join(RESULTS, 'mechanism_%s.txt' % CONFIG), 'w') as f:
        f.write('M  K   i0-bin    n     P(new in 0)  i0/K     P(rem in 0)\n')
        f.write('(JOINT row: P(new in 0 | rem in 0), mean i/K, '
                'P(new in 0 | rem in 1))\n')
        f.write('(LVL rows: same-mode rate, i/K, move rate, by depth w)\n')
        for row in mech:
            f.write('%d %4d  %-10s %8d  %.4f  %.4f  %.4f\n' % row)
    print('wrote', os.path.join(RESULTS, 'mechanism_%s.txt' % CONFIG))


def conditioned_main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    Ks2 = (10, 14, 20, 28, 40, 56, 80, 112)
    cmap = plt.get_cmap('viridis')
    jobs = [(4, 2, '4 modes, 2-dim'), (2, 2, '2 modes, 2-dim'),
            (2, 8, '2 modes, 8-dim')]
    bins_by_M = {4: [0.0, 0.15, 0.25, 0.35, 0.5],
                 2: [0.0, 0.35, 0.45, 0.55, 1.01]}
    summary = []
    for M, ndim, title in jobs:
        if M == 2 and ndim == 8:
            Ks = (40, 100, 200)
        else:
            Ks = Ks2
        edges = bins_by_M[M]
        ncol = 2
        nrow = int(np.ceil((len(edges) - 1) / ncol))
        fig, axes_all = plt.subplots(nrow, ncol,
                                     figsize=(6.5 * ncol, 4.2 * nrow),
                                     squeeze=False)
        axes = axes_all.ravel()
        for bi in range(len(edges) - 1):
            ax = axes[bi]
            lo, hi = edges[bi], edges[bi + 1]
            for ki, K in enumerate(Ks):
                color = cmap(0.08 + 0.84 * ki / (len(Ks) - 1))
                problem, pairs = load_pairs(M, K, ndim)
                sel = [p for p in pairs if lo < p[2] / K <= hi
                       and (p[2] > 0 and p[2] < K)]
                if len(sel) < 40:
                    continue
                sgrid = np.arange(0, max(W for _, _, _, _, W in sel))
                point, plo, phi = km_curve_pairs(sel, sgrid, K)
                mod = model_curve(sel, K, sgrid)
                lbl = 'K=%d (n=%d)' % (K, len(sel))
                ax.plot(sgrid, mod, color=color, lw=1.3,
                        label='transition matrix ' + lbl)
                step = max(1, len(sgrid) // 18)
                ax.errorbar(sgrid[::step], point[::step],
                            yerr=[point[::step] - plo[::step],
                                  phi[::step] - point[::step]],
                            fmt='o', ms=3, color=color,
                            label='simulation ' + lbl)
                for x in (0.1, 0.3, 1.0, 3.0):
                    s = int(round(x * K ** 2 / M))
                    if s < len(sgrid):
                        summary.append((M, ndim, lo, hi, K, x,
                                        float(point[s]), float(plo[s]),
                                        float(phi[s]), float(mod[s])))
            ax.set_title('%.2f < i(0)/K $\\leq$ %.2f' % (lo, hi))
            ax.set_ylim(-0.02, 1.02)
            ax.legend(fontsize=6)
            if bi % ncol == 0:
                ax.set_ylabel('P(this mode dies by s)')
            if bi >= len(edges) - 2:
                ax.set_xlabel('iterations in the separated regime s')
        for bi in range(len(edges) - 1, len(axes)):
            axes[bi].axis('off')
        fig.suptitle(title + ': mode death conditioned on entry occupancy',
                     y=1.0)
        fig.tight_layout()
        base = os.path.join(RESULTS, 'conditioned_%s_M%d_d%d' % (CONFIG, M, ndim))
        fig.savefig(base + '.pdf')
        fig.savefig(base + '.png', dpi=110)
        plt.close(fig)
        print('wrote', base + '.pdf')

    with open(os.path.join(RESULTS, 'conditioned_summary_%s.txt' % CONFIG), 'w') as f:
        f.write('M nd ratio-lo ratio-hi K    x     measured [16,84%%]  '
                'matrix\n')
        for (M, nd, lo, hi, K, xq, v, vl, vh, mv) in summary:
            f.write('%d %2d  %.2f-%.2f  %4d  %.2f  %.4f [%.4f, %.4f]  '
                    '%.4f\n' % (M, nd, lo, hi, K, xq, v, vl, vh, mv))
    print('wrote conditioned_summary_%s.txt' % CONFIG)


def plane_main():
    global NS_TAG
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    configs = [('_perf', 'perfect', 'exact per-mode', 'k'),
               ('', 'slice4', 'slice nsteps=4', 'C0'),
               ('_ns8', 'slice8', 'slice nsteps=8', 'C3'),
               ('_ns32', 'slice32', 'slice nsteps=32', 'C4')]
    grids = {
        (2, 2): dict(Ks=(10, 14, 20, 28, 40, 56, 80, 112),
                     edges=[0.0, 0.35, 0.45, 0.55, 1.01]),
        (4, 2): dict(Ks=(10, 14, 20, 28, 40, 56, 80, 112),
                     edges=[0.0, 0.15, 0.25, 0.35, 0.5]),
        (2, 8): dict(Ks=(40, 100, 200), edges=[0.0, 0.35, 0.45, 0.55, 1.01]),
    }
    bin_names = ['lo', 'mid-lo', 'mid-hi', 'hi']

    pooled = collect_pooled(grids, configs)

    out = []
    # per (M, dim) figure: rescaled collapse + calibration plane
    for (M, ndim) in sorted(grids.keys()):
        gr = grids[(M, ndim)]
        fig, axes = plt.subplots(1, 2, figsize=(5.4, 4.0))
        n_curves = 0
        for config in ('perfect', 'slice4', 'slice8', 'slice32'):
            st = CONFIG_STYLE[config]
            for (cf, M2, nd2, bi) in sorted(pooled.keys()):
                if cf != config or M2 != M or nd2 != ndim:
                    continue
                curves = pooled[(cf, M2, nd2, bi)]
                x, km, mod, cov = average_curves(curves)
                vis = cov > 0
                bin_lbl = bin_range_labels(gr['edges'])[bi]
                ls = ['-', '--', '-.', ':'][bi % 4]
                axes[0].plot(x[vis], km[vis], color=st['color'], ls=ls,
                             lw=1.4,
                             label='%s %s' % (st['label'], bin_lbl))
                axes[1].plot(mod[vis], km[vis], color=st['color'], ls=ls,
                             lw=1.4, label='%s %s' % (st['label'], bin_lbl))
                n_curves += 1
                v = vis & np.isfinite(mod) & (mod > 0)
                if v.any() and mod[v].max() > 0.5:
                    i_half = np.searchsorted(mod[v], 0.5)
                    out.append('%s M=%d d=%d bin=%s: model P=0.5 at x=%.3g; '
                               'measured there %.3f' % (
                                   config, M, ndim, bin_lbl, x[v][i_half],
                                   km[v][i_half]))
        axes[0].set_xlabel('iterations in the separated regime / (K$^2 p$)')
        axes[0].set_ylabel('P(this mode dies by s)')
        axes[1].set_xlabel('transition matrix P(death by s)')
        axes[1].set_ylabel('measured P(death by s)')
        for i_ax, ax in enumerate(axes):
            ax.set_ylim(-0.02, 1.02)
            ax.set_title('%d modes, %d-dim: %s' % (
                M, ndim, ('normalized-time collapse',
                          'calibration plane')[i_ax]), fontsize=9)
            ax.legend(fontsize=6)
        axes[1].plot([0, 1], [0, 1], 'k-', lw=0.8)
        fig.suptitle('%d modes, %d-dim' % (M, ndim), fontsize=10)
        fig.tight_layout()
        base = os.path.join(RESULTS, 'collapse_plane_M%d_d%d' % (M, ndim))
        fig.savefig(base + '.pdf')
        fig.savefig(base + '.png', dpi=110)
        plt.close(fig)
        print('wrote', base + '.pdf, %d pooled curves' % n_curves)

    # everything-on-one-plane: three vertical calibration panels
    panel_defs = [(2, 2, '2 modes, d=2'), (4, 2, '4 modes, d=2'),
                  (2, 8, '2 modes, d=8')]

    fig, axes = plt.subplots(3, 1, figsize=(4.2, 9.0))
    for pi, (ax, (M, ndim, ttl)) in enumerate(zip(axes, panel_defs)):
        gr = grids[(M, ndim)]
        ax.plot([0, 1], [0, 1], 'k-', lw=0.8)
        first = {}
        for config in ('perfect', 'slice4', 'slice8', 'slice32'):
            st = CONFIG_STYLE[config]
            for (cf, M2, nd2, bi) in sorted(pooled.keys()):
                if cf != config or M2 != M or nd2 != ndim:
                    continue
                curves = pooled[(cf, M2, nd2, bi)]
                x, km, mod, cov = average_curves(curves)
                vis = cov > 0
                show_label = (config not in first) if pi == 0 else False
                ax.plot(mod[vis], km[vis], color=st['color'],
                        lw=(1.6 if config == 'perfect' else 0.4)
                        + BIN_LW[bi % 4],
                        alpha=1.0 if config == 'perfect' else 0.75,
                        zorder=7 if config == 'perfect' else 2,
                        label=st['label'] if show_label else None)
                first[config] = True
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel('transition matrix P(death by s)')
        ax.set_ylabel('measured P(death by s)')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        if pi == 0:
            st32 = CONFIG_STYLE['slice32']
            ax.plot([], [], color=st32['color'], lw=1.2,
                    label=st32['label'])
            ax.legend(fontsize=7, loc='upper left')
        else:
            from matplotlib.lines import Line2D
            handles = [Line2D([], [], color='gray', lw=lw) for lw in BIN_LW]
            ax.legend(handles, bin_range_labels(gr['edges']), fontsize=7,
                      loc='lower right' if pi == 2 else 'upper left',
                      title='initial ratio $i_0/K$', handlelength=2.8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'collapse_plane_all.pdf'))
    fig.savefig(os.path.join(RESULTS, 'collapse_plane_all.png'), dpi=110)
    plt.close(fig)
    print('wrote collapse_plane_all.pdf')

    with open(os.path.join(RESULTS, 'collapse_plane_summary.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote collapse_plane_summary.txt')


def margin_main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    # panel 1: fresh-margin distributions
    ax = axes[0]
    xs = np.linspace(1e-3, 1, 200)
    cases = [(8, 40, 'margin_nd8_M2_K0040', 'C0', '-'),
             (2, 40, 'margin_nd2_M2_K0040', 'C1', '-'),
             (8, 200, 'margin_nd8_M2_K0200', 'C0', '--'),
             (2, 112, 'margin_nd2_M2_K0112', 'C1', '--')]
    # the margin-study dirs are tagged by the sampler's nsteps = 4*ndim
    cases = [(nd, K, sd + (('_ns%d' % (4 * nd)) if NS_TAG else ''), c, ls)
             for (nd, K, sd, c, ls) in cases]
    deep = {}
    for ndim, K, subdir, color, ls in cases:
        fr = fresh_depth_fractions(ndim, K, subdir)
        P = np.array([(fr <= x).mean() for x in xs])
        ax.plot(xs, P, color=color, ls=ls, lw=1.5,
                label='measured d=%d K=%d' % (ndim, K))
        if K == 40:
            ax.plot(xs, xs ** (ndim / 2.0), color=color, lw=0.8, ls=':',
                    label='uniform ball d=%d' % ndim)
        deep[(ndim, K)] = (fr <= 0.5).mean()
        out.append('d=%d K=%d: n=%d fresh draws; P(w_new/w_t<=0.5)=%.4f '
                   'P(<=0.9)=%.3f; uniform-ball: %.3f / %.4f' % (
                       ndim, K, len(fr), deep[(ndim, K)],
                       (fr <= 0.9).mean(), 0.5 ** (ndim / 2.0),
                       0.9 ** (ndim / 2.0)))
    ax.set_xscale('log')
    ax.set_xlabel('w_new / w_t (1 = born at threshold surface)')
    ax.set_ylabel('CDF of fresh-point depth fraction')
    ax.legend(fontsize=7)
    ax.set_title('fresh replacements: depth below threshold')

    # panel 2: deep-landing fraction (the inward solid angle)
    ax = axes[1]
    labels = ['d=2 K=40', 'd=8 K=40', 'd=2 K=112', 'd=8 K=200']
    vals = [deep[(2, 40)], deep[(8, 40)], deep[(2, 112)], deep[(8, 200)]]
    ax.semilogy(range(4), vals, 'o-', color='C2')
    for i, v in enumerate(vals):
        ax.annotate('%.3f' % v, (i, v), fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel('P(fresh point lands deep, w_new/w_t < 0.5)')
    ax.set_title('deep-interior landings (age-clock resets)')

    # panel 3: removal excess of small modes
    ax = axes[2]
    for (M, K, ndim, color, ls) in [(2, 40, 8, 'C0', '-'),
                                    (2, 200, 8, 'C0', '--'),
                                    (2, 40, 2, 'C1', '-'),
                                    (2, 112, 2, 'C1', '--')]:
        rows = removal_excess(M, K, ndim)
        if not rows:
            continue
        i_vals = [r[0] for r in rows]
        exc = [r[3] for r in rows]
        ax.plot(np.array(i_vals) / K, exc, 'o-', ms=3, color=color,
                ls=ls, label='d=%d K=%d' % (ndim, K))
        for r in rows[:4]:
            out.append('removal excess d=%d K=%d i=%d (i/K=%.3f): '
                       'P(rem|m)/[i_m/K] mode0=%.2f mode1=%.2f '
                       'mean=%.2f' % (
                           ndim, K, r[0], r[0] / K, r[1], r[2], r[3]))
    ax.axhline(1.0, color='k', lw=0.6)
    ax.set_xlabel('i_m / K')
    ax.set_ylabel('P(removed in m) / (i_m/K)')
    ax.set_ylim(0, 3)
    ax.legend(fontsize=7)
    ax.set_title('removal excess of small modes (drain)')

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'margin_figure_%s_d8.pdf' % CONFIG))
    fig.savefig(os.path.join(RESULTS, 'margin_figure_%s_d8.png' % CONFIG), dpi=110)

    with open(os.path.join(RESULTS, 'margin_summary_%s.txt' % CONFIG), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote margin_figure_%s_d8.pdf and margin_summary_%s.txt' % (CONFIG, CONFIG))


def eggbox_main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    problem = Eggbox()
    masses = problem.mode_masses()
    cls = classify(problem)
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {200: 'C0', 400: 'C1', 800: 'C2'}
    first_urn = True
    ax = axes[0]
    for K in (200, 400, 800):
        problem, runs = load_eggbox(K)
        if len(runs) == 0:
            continue
        alive_entry = np.array([(r['cw'][0] > 0).sum() for r in runs])
        out.append('K=%d: N=%d runs; modes alive at entry: mean %.2f '
                   '(of %d); multinomial prediction %.2f' % (
                       K, len(runs), alive_entry.mean(), problem.M,
                       (1 - (1 - masses) ** K).sum()))
        for c in ('corner', 'edge', 'interior'):
            cols = np.where(cls == c)[0]
            frac_dead = float(np.mean([(r['cw'][0][cols] == 0).mean()
                                       for r in runs]))
            p_m = masses[cols].mean()
            occ = float(np.mean([r['cw'][0][cols].mean() for r in runs]))
            out.append('  %-9s P(dead at entry) = %.3f (multinomial %.3f), '
                       'mean entry occ %.2f (K*p_m %.2f)' % (
                           c, frac_dead, (1 - p_m) ** K, occ, K * p_m))
        n_deaths = 0
        n_refills = 0
        deaths_cls = {c: 0 for c in ('corner', 'edge', 'interior')}
        for r in runs:
            died = (r['cw'] == 0)
            newdeath = died[1:] & ~died[:-1]
            refill = ~died[1:] & died[:-1]
            n_deaths += int(newdeath.any(axis=1).sum())
            n_refills += int(refill.any(axis=1).sum())
            for c in deaths_cls:
                cols = np.where(cls == c)[0]
                deaths_cls[c] += int(newdeath[:, cols].any(axis=1).sum())
        out.append('  separated-regime deaths: %d total (%s); refills of emptied '
                   'modes: %d' % (
                       n_deaths,
                       ', '.join('%s %d' % (c, n)
                                 for c, n in deaths_cls.items()),
                       n_refills))
        sgrid = np.arange(0, max(r['W'] for r in runs))
        s_max_obs = max(r['W'] for r in runs) - 1
        point, lo, hi, n_cond = km_any_lost(runs, sgrid)
        init_states = np.array([r['cw'][0] for r in runs
                                if (r['cw'][0] > 0).all()])
        s_pred = np.unique(np.geomspace(1, max(2, s_max_obs), 60).astype(int))
        urn = None
        if len(init_states) > 5 and n_cond > 3:
            urn = predict.pevol_m_urn(
                K, problem.M, s_pred, nreps=20000, init_states=init_states,
                chunk=20000)
            ax.plot(s_pred, urn, color=colors[K], lw=1.4,
                    label="state model" if first_urn else None)
            first_urn = False
        vis = sgrid <= s_max_obs
        step = max(1, vis.sum() // 20)
        ax.errorbar(sgrid[vis][::step], point[vis][::step],
                    yerr=[point[vis][::step] - lo[vis][::step],
                          hi[vis][::step] - point[vis][::step]],
                    fmt='o', ms=3.5, color=colors[K],
                    label='eggbox K=%d (N=%d)' % (K, n_cond))
        for x in (300, 1000, 3000):
            if x < len(point) and urn is not None:
                out.append('  P(any lost by s=%d): measured %.3f '
                           '[%.3f, %.3f]  urn %.3f' % (
                               x, point[x], lo[x], hi[x],
                               float(np.interp(x, s_pred, urn))))

        # right panel: alive-mode count evolution
        nmax = min(r['W'] for r in runs)
        sgrid2 = np.unique(np.geomspace(1, max(2, nmax - 1), 50).astype(int))
        alive_mean = [np.mean([(r['cw'][s] > 0).sum() for r in runs
                               if r['W'] > s]) for s in sgrid2]
        axes[1].plot(sgrid2, alive_mean, 'o-', ms=3, color=colors[K],
                     label='eggbox K=%d' % K)
        if len(init_states) > 5:
            alive_urn = urn_alive_trajectory(init_states, int(sgrid2.max()))
            axes[1].plot(sgrid2, alive_urn[sgrid2], '-', color=colors[K],
                         lw=1, label='urn K=%d' % K)

    ax.set_xscale('log')
    ax.set_xlabel('iterations in the separated regime t')
    ax.set_ylabel('P(lose $\\geq 1$ of 18 modes by t)')
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    axes[1].set_xscale('log')
    axes[1].set_xlabel('iterations in the separated regime t')
    axes[1].set_ylabel('mean number of alive modes (of 18)')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'eggbox_curves_%s.pdf' % CONFIG))
    fig.savefig(os.path.join(RESULTS, 'eggbox_curves_%s.png' % CONFIG), dpi=110)

    with open(os.path.join(RESULTS, 'eggbox_summary_%s.txt' % CONFIG), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote eggbox_summary_%s.txt and eggbox_curves_%s.pdf' % (CONFIG, CONFIG))



def main():
    ap = argparse.ArgumentParser(
        description='Run one or more of the analyses.')
    ap.add_argument('analyses', nargs='+',
                    choices=['curves', 'conditioned', 'plane', 'margin',
                             'eggbox', 'all'])
    ap.add_argument('--ns-tag', default=os.environ.get('NS_TAG', ''))
    ap.add_argument('--config', default=None)
    a = ap.parse_args()
    global NS_TAG, CONFIG
    NS_TAG = a.ns_tag
    CONFIG = a.config or {'': 'slice4', '_ns8': 'slice8',
                          '_ns32': 'slice32',
                          '_perf': 'perfect'}.get(NS_TAG,
                                                  NS_TAG.strip('_'))
    fns = dict(curves=curves_main, conditioned=conditioned_main,
               plane=plane_main, margin=margin_main, eggbox=eggbox_main)
    targets = []
    for name in a.analyses:
        if name == 'all':
            targets += ['curves', 'conditioned', 'plane', 'margin',
                        'eggbox']
        else:
            targets.append(name)
    for name in targets:
        print('=== %s (config=%s, NS_TAG=%r) ===' % (name, CONFIG, NS_TAG))
        fns[name]()


if __name__ == '__main__':
    main()
