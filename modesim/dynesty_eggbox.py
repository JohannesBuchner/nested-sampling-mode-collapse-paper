"""Mode-loss measurement with dynesty's MultiNest-style algorithm.

dynesty's `NestedSampler(bound='multi', sample='unif')` is the dynesty
implementation of the MultiNest approach: the live points are clustered
into overlapping ellipsoids and the replacement is drawn uniformly from
within their union - i.e. the replacement's mode is volume-proportional,
NOT seed-inherited as the paper's walk assumes.

This measures the mode-loss probability of that algorithm on the 2d
eggbox (18 modes) for various K, tracing the occupancy of every mode at
every iteration via the sampler's live set.

Run:   python dynesty_eggbox.py --K 100 --nruns 100 --procs 8
Analyze: python dynesty_eggbox.py --analyze --Ks 100 200 400
        (writes eggbox_curves_dynesty.pdf + comparison vs slice4/urn)
"""

import argparse
import glob
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

from problems import Eggbox  # noqa: E402

RESULTS = os.path.join(HERE, 'results', 'runs')
OUT = os.path.join(HERE, 'results')

# window entry level and ladder depth: same definitions as the
# UltraNest eggbox analysis (Eggbox.L_entry; the window ladder is
# ~35 e-folds, so ~40 K iterations cover it with margin)


def run_one_dynesty(K, seed, maxiter_mult=40, bound='multi',
                    sample='unif', stop_dlogl=0.3, enlarge=None):
    """One dynesty run on the 2d eggbox with occupancy tracing.

    Returns a dict with the same keys the eggbox analysis reads:
    Lmin (threshold per iteration), counts (mode occupancies of the
    live set per iteration), seed, niter, logz.
    """
    import dynesty
    prob = Eggbox()

    def loglike(v):
        return float(prob.loglike(np.asarray(v)[None, :])[0])

    def pt(u):
        return 10 * np.pi * np.asarray(u, dtype=float)

    rstate = np.random.default_rng(seed)
    sampler = dynesty.NestedSampler(loglike, pt, 2, nlive=K,
                                    bound=bound, sample=sample,
                                    rstate=rstate, enlarge=enlarge)
    gen = sampler.sample(maxiter=maxiter_mult * K, maxcall=int(1e9),
                         dlogz=1e-10)
    # stop 0.3 nats below the peak: below that the multi-ellipsoid
    # clusters hold only ~1-3 points, the ellipsoids degenerate and
    # acceptance collapses (a crawl zone). Mode deaths sit at
    # delta ~ delta_entry / i_entry = [0.4 .. 1.5] nats (occupancy ~ 1),
    # so a 0.3 cap censors only the rare walk-tail deaths (the KM
    # handles the right-censoring)
    stop_logl = prob.C - stop_dlogl
    Lmins = [float(sampler.live_logl.min())]  # worst of the initial set
    counts = [np.bincount(prob.mode_of_u(sampler.live_u),
                          minlength=prob.M)]
    logz = -np.inf
    ncall = 0
    for res in gen:
        loglstar = float(res[3])
        if loglstar > stop_logl:
            break
        logz = float(res[5])
        counts.append(np.bincount(prob.mode_of_u(sampler.live_u),
                                  minlength=prob.M))
        Lmins.append(loglstar)
        try:
            ncall += int(res[12])
        except (TypeError, ValueError):
            pass
    return dict(K=K, seed=seed, niter=len(Lmins), ncall=ncall,
                logz=logz,
                Lmin=np.array(Lmins, dtype=float),
                counts=np.array(counts, dtype=int),
                sampler='%s/%s' % (bound, sample))


def cell_dir(K, tag=''):
    return os.path.join(RESULTS, 'eggbox_K%04d' % K + tag)


def run_cell(args):
    K, seed, nsteps_unused, maxiter_mult, enlarge, tag = args
    outdir = cell_dir(K, '_dynesty' + tag)
    outfile = os.path.join(outdir, 'run%05d.npz' % seed)
    if os.path.exists(outfile):
        return outfile
    try:
        run = run_one_dynesty(K, seed, maxiter_mult=maxiter_mult,
                              enlarge=enlarge)
    except (AssertionError, ValueError, np.linalg.LinAlgError,
            FloatingPointError) as e:
        print('  seed %d failed: %s' % (seed, type(e).__name__), flush=True)
        return outfile
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(outfile, **run)
    return outfile


def run_campaign(K, nruns, procs, maxiter_mult=40, enlarge=None, tag=''):
    from multiprocessing import Pool
    jobs = [(K, seed, 0, maxiter_mult, enlarge, tag)
            for seed in range(1, nruns + 1)]
    with Pool(procs) as pool:
        for i, path in enumerate(pool.imap_unordered(run_cell, jobs)):
            print('  [%d/%d] %s' % (i + 1, nruns, os.path.basename(path)),
                  flush=True)


def load_runs(K, tag='_dynesty'):
    """Runs of one cell as (Lmin, counts) tuples, window-truncated."""
    import analyze as az
    problem = Eggbox()
    runs = []
    for path in sorted(glob.glob(os.path.join(
            cell_dir(K, tag), 'run*.npz'))):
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
        e = np.where(Lmin > problem.L_entry)[0]
        if len(e) == 0:
            continue
        e = int(e[0])
        runs.append(dict(K=Krun, seed=int(run['seed']), e=e,
                         cw=counts[e:], W=len(counts) - e))
    return runs


def analyze(Ks=(200, 400, 800), tag='_dynesty', compare_tag='',
            compare_label='UltraNest slice'):
    """P(any of 18 modes lost) vs the neutral urn, per K; plus a
    combined figure overlaying the comparison sampler."""
    import analyze as az  # the merged module has the eggbox helpers
    import predict  # noqa: F401  (az re-exports; used via az.predict)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    problem = Eggbox()
    masses = problem.mode_masses()
    out = []
    fig, axes = plt.subplots(1, len(Ks), figsize=(4.0 * len(Ks), 3.8),
                             squeeze=False, sharey=True)
    for ai, K in enumerate(Ks):
        ax = axes[0][ai]
        runs = load_runs(K, tag)
        if not runs:
            continue
        alive_entry = np.array([(r['cw'][0] > 0).sum() for r in runs])
        out.append('K=%d (%s): N=%d runs; modes alive at entry: mean %.2f '
                   '(multinomial %.2f)' % (
                       K, tag, len(runs), alive_entry.mean(),
                       (1 - (1 - masses) ** K).sum()))
        sgrid = np.arange(0, max(r['W'] for r in runs))
        s_max_obs = max(r['W'] for r in runs) - 1
        point, plo, phi, n_cond = az.km_any_lost(runs, sgrid)
        init_states = np.array([r['cw'][0] for r in runs
                                if (r['cw'][0] > 0).all()])
        s_pred = np.unique(np.geomspace(
            1, max(2, s_max_obs), 60).astype(int))
        urn = None
        if len(init_states) > 5 and n_cond > 3:
            urn = az.predict.pevol_m_urn(
                K, problem.M, s_pred, nreps=20000,
                init_states=init_states, chunk=20000)
            ax.plot(s_pred, urn, color='C3', lw=1.4,
                    label="paper's model with measured live point ratio")
        vis = sgrid <= s_max_obs
        step = max(1, vis.sum() // 20)
        ax.errorbar(sgrid[vis][::step], point[vis][::step],
                    yerr=[point[vis][::step] - plo[vis][::step],
                          phi[vis][::step] - point[vis][::step]],
                    fmt='o', ms=3.5, color='C2',
                    label='dynesty multi-ell')
        # overlay the comparison sampler if available
        _, runs_cmp = az.load_eggbox(K, tag=compare_tag)
        if runs_cmp:
            e_cmp = [r['e'] for r in runs_cmp]
            cw_cmp = [r['cw'] for r in runs_cmp]
            ev = []
            for r in runs_cmp:
                dead = (r['cw'] == 0).any(axis=1)
                idx = np.where(dead)[0]
                ev.append((int(idx[0]) if len(idx) else None, r['W']))
            ev = [(s, W) for s, W in ev if W > 0 and s != 0]
            sc = np.array([s if s is not None else 10 ** 9 for s, W in ev])
            Ws = np.array([W for s, W in ev], dtype=float)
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
            pt_cmp = km(sc, Ws)[sgrid]
            v2 = sgrid <= max(W for _, W in ev) - 1
            st2 = max(1, v2.sum() // 20)
            ax.plot(sgrid[v2][::st2], pt_cmp[v2][::st2], '-', ms=3,
                    color='C0', alpha=0.8,
                    label=compare_label + ' (N=%d)' % len(ev))
        for x in (300, 1000, 3000):
            if x < len(point) and urn is not None:
                out.append('  P(any lost by s=%d): measured %.3f '
                           '[%.3f, %.3f]  urn %.3f' % (
                               x, point[x], plo[x], phi[x],
                               float(np.interp(x, s_pred, urn))))
        ax.set_xscale('log')
        ax.set_xlabel('iterations in the separated regime s')
        if ai == 0:
            ax.set_ylabel('P(lose $\\geq 1$ of 18 modes by s)')
        ax.set_ylim(-0.02, 1.02)
        ax.set_title('K=%d' % K, fontsize=9)
        ax.legend(fontsize=6)
    fig.tight_layout()
    base = os.path.join(OUT, 'eggbox_curves%s' % tag)
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=110)
    plt.close(fig)

    with open(os.path.join(OUT, 'eggbox_summary%s.txt' % tag),
              'w') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote', base + '.pdf and eggbox_summary%s.txt' % tag)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=None)
    p.add_argument('--Ks', type=int, nargs='+', default=(200, 400, 800))
    p.add_argument('--nruns', type=int, default=100)
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--maxiter-mult', type=int, default=40)
    p.add_argument('--enlarge', type=float, default=None)
    p.add_argument('--tag', default='')
    p.add_argument('--analyze', action='store_true')
    a = p.parse_args()
    if a.analyze:
        analyze(Ks=tuple(a.Ks) if a.Ks else (200, 400, 800))
    elif a.K is not None:
        run_campaign(a.K, a.nruns, a.procs, a.maxiter_mult,
                     enlarge=a.enlarge, tag=a.tag)
    else:
        p.error('--K or --analyze required')


if __name__ == '__main__':
    main()
