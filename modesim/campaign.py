"""Run the simulation campaign cells.

Subcommands:
  gauss   M equal Gaussians, ndim dims   (--M --K --ndim --nsteps --sampler
                                          --nruns --max-iters --sigma --d)
  eggbox  the 18-peak eggbox             (--K --nruns --nsteps --procs)
  margin  instrumented rerun subsets recording new-point likelihoods
                                          (--procs)

Runs are saved as resumable per-seed npz files under results/runs/;
existing files are skipped (that per-run skip is the memoization:
killed campaigns resume where they stopped, and each run - seconds to
an hour - lands on disk as soon as it finishes).
"""

import argparse
import os
import sys
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))

from problems import MGaussians, Eggbox, run_one  # noqa: E402

RESULTS = os.path.join(HERE, 'results', 'runs')

# iteration budget: x_target = t/(K^2 p); capped by the numerical ladder
# length (volume e-folds above the float-precision floor; for the
# Gaussians ~ (ndim/2) * (ln w_entry + 32); runs that stall earlier are
# censored)
X_TARGET = 3.0
W_FLOOR = 1e-14


def ladder_cap(ndim, sigma=0.02, d=0.4):
    """Volume e-folds from window entry down to the float-precision floor."""
    w_saddle = d ** 2 / (8.0 * sigma ** 2)
    w_entry = w_saddle * 4.0 / 9.0
    return (ndim / 2.0) * np.log(w_entry / W_FLOOR)


def cell_params(M, K, ndim=8):
    p = 1.0 / M
    return int(min(X_TARGET * p * K ** 2, ladder_cap(ndim) * K))


def save_run(outdir, seed, run):
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, 'run%05d.npz' % seed)
    np.savez_compressed(outfile, **run)
    return outfile


def run_gauss_cell(args):
    """One Gaussian-problem run; resumable, crash-tolerant per seed."""
    M, K, seed, nsteps, sigma, d, max_iters, ndim, sampler = args
    tag = '' if nsteps == 4 else '_ns%d' % nsteps
    if sampler != 'slice':
        tag += '_perf'
    outdir = os.path.join(RESULTS, 'M%d_K%04d_nd%d' % (M, K, ndim) + tag)
    outfile = os.path.join(outdir, 'run%05d.npz' % seed)
    if os.path.exists(outfile):
        return outfile
    problem = MGaussians(ndim=ndim, M=M, sigma=sigma, d=d)
    try:
        run = run_one(problem, K=K, seed=seed, max_iters=max_iters,
                      nsteps=nsteps, sampler_kind=sampler)
    except Exception as e:
        print('  seed %d failed: %s' % (seed, type(e).__name__), flush=True)
        return outfile
    return save_run(outdir, seed, run)


def gauss_main(a):
    t_max = a.max_iters or cell_params(a.M, a.K, a.ndim)
    jobs = [(a.M, a.K, seed, a.nsteps, a.sigma, a.d, t_max, a.ndim,
             a.sampler) for seed in range(1, a.nruns + 1)]
    print('M=%d K=%d ndim=%d sampler=%s: %d runs, t_max=%d' % (
        a.M, a.K, a.ndim, a.sampler, len(jobs), t_max), flush=True)
    with Pool(a.procs) as pool:
        for i, path in enumerate(pool.imap_unordered(run_gauss_cell, jobs)):
            print('  [%d/%d] %s' % (i + 1, len(jobs),
                                    os.path.basename(path)), flush=True)


def run_eggbox_cell(args):
    """One eggbox run; resumable, crash-tolerant per seed."""
    K, seed, nsteps, max_iters = args
    tag = '' if nsteps == 4 else '_ns%d' % nsteps
    outdir = os.path.join(RESULTS, 'eggbox_K%04d' % K + tag)
    outfile = os.path.join(outdir, 'run%05d.npz' % seed)
    if os.path.exists(outfile):
        return outfile
    problem = Eggbox()
    run = None
    # near the peak, slice steps can return points equal to machine
    # precision, and UltraNest's final logz_sequence then draws
    # beta(1, nlive=0) -> ValueError; retry with a jittered seed
    for attempt in range(8):
        useed = seed + 1000003 * attempt
        try:
            run = run_one(problem, K=K, seed=useed, max_iters=max_iters,
                          nsteps=nsteps, sampler_kind='slice')
            break
        except Exception as e:
            print('  seed %d (try %d, useed %d) failed: %s' % (
                seed, attempt, useed, type(e).__name__), flush=True)
    if run is None:
        return outfile
    run['seed'] = seed
    return save_run(outdir, seed, run)


def eggbox_main(a):
    p_min = Eggbox().mode_masses().min()
    t_max = a.max_iters or int(35.0 * a.K)
    jobs = [(a.K, seed, a.nsteps, t_max) for seed in range(1, a.nruns + 1)]
    print('eggbox K=%d: p_min=%.4f, t_max=%d' % (a.K, p_min, t_max),
          flush=True)
    with Pool(a.procs) as pool:
        for i, path in enumerate(pool.imap_unordered(
                run_eggbox_cell, jobs)):
            print('  [%d/%d] %s' % (i + 1, a.nruns,
                                    os.path.basename(path)), flush=True)


MARGIN_CELLS = [(8, 2, 40, 60, 4), (2, 2, 40, 60, 4),
                (8, 2, 200, 30, 4), (2, 2, 112, 30, 4),
                (8, 2, 40, 60, 32), (2, 2, 40, 60, 8),
                (8, 2, 200, 30, 32), (2, 2, 112, 30, 8)]


def margin_job(args):
    ndim, M, K, seed, nsteps = args
    outdir = os.path.join(RESULTS, 'margin_nd%d_M%d_K%04d' % (ndim, M, K)
                          + ('' if nsteps == 4 else '_ns%d' % nsteps))
    outfile = os.path.join(outdir, 'run%05d.npz' % seed)
    if os.path.exists(outfile):
        return outfile
    problem = MGaussians(ndim=ndim, M=M, sigma=0.02, d=0.4)
    try:
        run = run_one(problem, K=K, seed=seed,
                      max_iters=cell_params(M, K, ndim), nsteps=nsteps)
    except Exception as e:
        print('  seed %d failed: %s' % (seed, type(e).__name__), flush=True)
        return outfile
    os.makedirs(outdir, exist_ok=True)
    return save_run(outdir, seed, run)


def margin_main(a):
    jobs = [(nd, M, K, seed, nsteps)
            for (nd, M, K, N, nsteps) in MARGIN_CELLS
            for seed in range(1, N + 1)]
    print('margin study: %d runs' % len(jobs), flush=True)
    with Pool(a.procs) as pool:
        for i, path in enumerate(pool.imap_unordered(margin_job, jobs)):
            print('  [%d/%d]' % (i + 1, len(jobs)), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gauss')
    g.add_argument('--M', type=int, required=True)
    g.add_argument('--K', type=int, required=True)
    g.add_argument('--ndim', type=int, default=8)
    g.add_argument('--nsteps', type=int, default=4)
    g.add_argument('--sampler', default='slice',
                   choices=['slice', 'perfect'])
    g.add_argument('--nruns', type=int, required=True)
    g.add_argument('--procs', type=int, default=8)
    g.add_argument('--sigma', type=float, default=0.02)
    g.add_argument('--d', type=float, default=0.4)
    g.add_argument('--max-iters', type=int, default=None)
    e = sub.add_parser('eggbox')
    e.add_argument('--K', type=int, required=True)
    e.add_argument('--nruns', type=int, required=True)
    e.add_argument('--nsteps', type=int, default=4)
    e.add_argument('--procs', type=int, default=8)
    e.add_argument('--max-iters', type=int, default=None)
    m = sub.add_parser('margin')
    m.add_argument('--procs', type=int, default=8)
    a = p.parse_args()
    dict(gauss=gauss_main, eggbox=eggbox_main, margin=margin_main)[a.cmd](a)


if __name__ == '__main__':
    main()
