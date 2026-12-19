"""Problems, samplers and the single-run driver.

MGaussians: M equal isotropic Gaussians in the unit cube (the paper's
two-/four-mode test problem). Eggbox: the 18-peak eggbox likelihood.
RecordingSliceSampler: the real UltraNest slice sampler (mixture
proposal) wrapped to record per-replacement occupancy traces.
PerfectModeStepsampler: the exact per-mode constrained-sampling control
(seed inherited uniformly, replacement drawn by rejection from the
seed's mode component - the paper's faithful-LRPS assumption).
run_one: one nested sampling run with nlive fixed at K.
"""

import os
import sys
import numpy as np
from scipy import special, optimize


class MGaussians:
    """M equal isotropic Gaussians in ndim dimensions, flat cube prior.

    Mode centers: for M=2 at mid +/- delta e0; for M=4 at
    mid +/- delta (e0 +/- e1). d = 2*delta is the distance between the
    closest centers. The saddle between the closest modes has depth
    w_saddle = d^2/(8 sigma^2) below the peak likelihood C.
    """

    def __init__(self, ndim=8, M=2, sigma=0.02, d=0.4):
        assert M in (2, 4)
        self.paramnames = ['x%d' % i for i in range(int(ndim))]
        self.ndim = int(ndim)
        self.M = int(M)
        self.sigma = float(sigma)
        self.d = float(d)
        self.delta = d / 2.0
        self.mid = 0.5
        centers = np.zeros((M, ndim))
        if M == 2:
            centers[0, 0] = self.mid - self.delta
            centers[1, 0] = self.mid + self.delta
        else:
            for i, (s0, s1) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                centers[i, 0] = self.mid + s0 * self.delta
                centers[i, 1] = self.mid + s1 * self.delta
        self.centers = centers
        # peak likelihood of each component (normalized Gaussian)
        self.C = -0.5 * ndim * np.log(2 * np.pi * sigma ** 2)
        self.w_saddle = d ** 2 / (8.0 * sigma ** 2)
        self.L_saddle = self.C - self.w_saddle
        # entry level: gap between the two closest balls equals one ball
        # radius: r = d/3  <=>  w = d^2/(18 sigma^2) = (4/9) w_saddle
        self.L_entry = self.C - self.w_saddle * 4.0 / 9.0

    def loglike(self, v):
        """Normalized Gaussian mixture log-likelihood, vectorized (n, ndim)."""
        x = np.asarray(v, dtype=float)[..., :self.ndim]
        Ls = self.C - ((x[:, None, :] - self.centers[None, :, :]) ** 2) \
            .sum(axis=-1) / (2 * self.sigma ** 2)
        # logsumexp - log M
        amax = Ls.max(axis=-1)
        return amax + np.log(np.exp(Ls - amax[..., None]).sum(axis=-1)) \
            - np.log(self.M)

    def mode_of_u(self, us):
        """Mode index of live points given cube coordinates (n, ndim)."""
        us = np.asarray(us)
        if self.M == 2:
            return (us[:, 0] >= self.mid).astype(int)
        return ((us[:, 0] >= self.mid).astype(int) * 2
                + (us[:, 1] >= self.mid).astype(int))

    def mode_of_v(self, vs):
        vs = np.asarray(vs)
        if self.M == 2:
            return (vs[:, 0] >= self.mid).astype(int)
        return ((vs[:, 0] >= self.mid).astype(int) * 2
                + (vs[:, 1] >= self.mid).astype(int))


class RecordingSliceSampler:
    """SliceSampler (mixture proposal) that records mode occupancy.

    Wraps the real ``SliceSampler`` from ultranest.stepsampler.py. At
    every completed replacement (a returned, non-None point) it records
    the likelihood threshold, the occupancy counts of all M modes among
    the live points before the replacement, and the new point's mode.
    Between attempts (None returns) the live points do not change, so
    recording only on success gives the full occupancy trajectory.
    """

    def __init__(self, problem, nsteps=4):
        from ultranest.stepsampler import SliceSampler, \
            generate_mixture_random_direction
        self._sampler = SliceSampler(
            nsteps=nsteps,
            generate_direction=generate_mixture_random_direction,
        )
        self.problem = problem
        self.trace = []  # (Lmin, counts(M), new_mode, seed_mode, new_logl)
        self.ncall = 0

    def __getattr__(self, name):
        return getattr(self._sampler, name)

    def __next__(self, region, Lmin=None, us=None, Ls=None, transform=None,
                 loglike=None, ndraw=10, plot=False, tregion=None):
        try:
            u, p, L, nc = self._sampler.__next__(
                region, Lmin=Lmin, us=us, Ls=Ls, transform=transform,
                loglike=loglike, ndraw=ndraw, plot=plot, tregion=tregion)
        except ValueError:
            # degenerate slice interval at the numerical tail (the
            # shrinkage collapsed to a point); restart with a fresh chain
            self._sampler.new_chain(region)
            self._sampler.interval = None
            self._sampler.history = []
            return None, None, None, 0
        self.ncall += nc
        if u is not None:
            counts = np.bincount(
                self.problem.mode_of_u(us), minlength=self.problem.M)
            self.trace.append((
                float(Lmin),
                tuple(int(c) for c in counts),
                int(self.problem.mode_of_v(
                    np.asarray(p).reshape(1, -1))[0]),
                int(self.problem.mode_of_u(
                    us[self._sampler.starti:self._sampler.starti + 1])[0]),
                float(np.asarray(L).ravel()[0]),
            ))
        return u, p, L, nc


def run_one(problem, K, seed, max_iters=None, nsteps=4, verbose=False,
            sampler_kind='slice'):
    """Run one real nested sampling run; return trace and metadata.

    nlive is held fixed at K (min_num_live_points=K, cluster_num_live_points=0,
    improvement loops off). dlogz is set above sqrt(1000)/K so the integrator's
    accuracy-based live-point floor does not silently raise nlive (it does not
    affect termination, which is governed by frac_remain/Lepsilon/max_iters).
    frac_remain/Lepsilon are set negligibly small so the run continues to
    max_iters (or a numerical plateau), letting us observe the collapse
    probability over the full range of iteration counts; the analysis marks
    where a naturally-terminating run (frac_remain=0.01) would stop.
    The region uses a guarded MLFriends: at the numerical tail the live
    points clump onto the peaks and the region build can hit degenerate
    covariances; the guarded class falls back to a trivial region (the
    slice sampler here does not use the region for correctness).
    """
    import logging
    from ultranest import ReactiveNestedSampler
    from ultranest.mlfriends import MLFriends

    class RobustMLFriends(MLFriends):
        def compute_enlargement(self, *a, **k):
            try:
                return MLFriends.compute_enlargement(self, *a, **k)
            except (AssertionError, np.linalg.LinAlgError,
                    FloatingPointError):
                return 4.0, 1.0

        def create_ellipsoid(self, *a, **k):
            try:
                return MLFriends.create_ellipsoid(self, *a, **k)
            except (AssertionError, np.linalg.LinAlgError,
                    FloatingPointError):
                pass

    np.random.seed(seed)
    if sampler_kind == 'perfect':
        stepsampler = PerfectModeStepsampler(problem)
    else:
        stepsampler = RecordingSliceSampler(problem, nsteps=nsteps)
    sampler = ReactiveNestedSampler(
        problem.paramnames,
        problem.loglike,
        vectorized=True,
        log_dir=None,
    )
    for h in list(sampler.logger.handlers):
        sampler.logger.removeHandler(h)
    sampler.logger.addHandler(logging.NullHandler())
    sampler.logger.propagate = False
    sampler.stepsampler = stepsampler
    result = sampler.run(
        show_status=False,
        viz_callback=False,
        dlogz=100.0,
        dKL=100.0,
        frac_remain=1e-300,
        Lepsilon=1e-300,
        min_ess=0,
        max_iters=max_iters,
        max_num_improvement_loops=0,
        min_num_live_points=K,
        cluster_num_live_points=0,
        region_class=RobustMLFriends,
    )
    trace = np.array(
        [(t[0],) + t[1] + (t[2], t[3], t[4]) for t in stepsampler.trace],
        dtype=float)
    if verbose:
        print('K=%d seed=%d: niter=%d ncall=%d logz=%.3f' % (
            K, seed, result['niter'], result['ncall'], result['logz']))
    return {
        'K': K,
        'seed': seed,
        'niter': result['niter'],
        'ncall': result['ncall'],
        'logz': result['logz'],
        'logzerr': result['logzerr'],
        'Lmin': trace[:, 0],
        'counts': trace[:, 1:1 + problem.M].astype(int),
        'new_mode': trace[:, -3].astype(int),
        'seed_mode': trace[:, -2].astype(int),
        'new_logl': trace[:, -1],
    }


class PerfectModeStepsampler:
    """Exact per-mode constrained sampling with seed inheritance.

    The paper's assumptions, implemented exactly: the seed is drawn
    uniformly from all K live points (the point about to be removed
    included), and the replacement is drawn by rejection from the
    constrained prior restricted to the seed's mode - for the
    two-Gaussian mixture the ball at pure depth C - Lmin - log 2 around
    the seed's center (this envelope covers the mode's component for
    thresholds above the saddle + 2 log 2; the acceptance test uses the
    true mixture likelihood, so the draw is exact). The replacement is
    an independent, uniform draw from the seed's mode component - no
    surface-birth bias, no lineage persistence.
    """

    nsteps = 0

    def __init__(self, problem):
        self.problem = problem
        self.trace = []
        self.ncall = 0
        self.nreject = 0

    def region_changed(self, Ls, region):
        pass

    def get_info_dict(self):
        return {'nreject': self.nreject}

    def __next__(self, region, Lmin=None, us=None, Ls=None, transform=None,
                 loglike=None, ndraw=10, plot=False, tregion=None):
        prob = self.problem
        i_plus = int((us[:, 0] >= prob.mid).sum()) if prob.M == 2 else \
            int(((us[:, 0] >= prob.mid).astype(int) * 2
                 + (us[:, 1] >= prob.mid).astype(int)).sum())
        seed_idx = np.random.randint(len(us))
        seed_mode = prob.mode_of_u(us[seed_idx:seed_idx + 1])[0]
        w_env = prob.C - Lmin - np.log(prob.M)
        attempts = 0
        while True:
            attempts += 1
            if w_env > 0:
                direction = np.random.normal(size=prob.ndim)
                direction /= np.sqrt((direction ** 2).sum())
                radius = prob.sigma * np.sqrt(2 * w_env) \
                    * np.random.uniform() ** (1.0 / prob.ndim)
                x = prob.centers[seed_mode] + radius * direction
            else:
                x = prob.centers[seed_mode].copy()
            L = float(prob.loglike(x[None, :])[0])
            self.ncall += 1
            if L >= Lmin:
                break
            self.nreject += 1
            assert attempts < 100000, (Lmin, w_env)
        x = np.minimum(np.maximum(x, 1e-15), 1 - 1e-15)
        new_mode = prob.mode_of_v(x.reshape(1, -1))[0]
        self.trace.append((
            float(Lmin),
            tuple(int(c) for c in np.bincount(
                prob.mode_of_u(us), minlength=prob.M)),
            int(new_mode),
            seed_mode,
            L,
        ))
        return (x.reshape((1, -1)), x.reshape((1, -1)), np.array([L]), 1)


THETA_MAX = 10 * np.pi


def _loglike_scalar(t1, t2):
    return 5 * np.log(2 + np.cos(t1 / 2) * np.cos(t2 / 2))


class Eggbox:
    def __init__(self):
        # peaks: theta_i/2 in {0, 2pi, 4pi} (cos=1 -> theta {0,4pi,8pi})
        # or {pi, 3pi, 5pi} (cos=-1 -> theta {2pi,6pi,10pi}), same sign
        ones = np.array([0.0, 4 * np.pi, 8 * np.pi])
        minus = np.array([2 * np.pi, 6 * np.pi, 10 * np.pi])
        peaks = []
        for a in ones:
            for b in ones:
                peaks.append((a, b))
        for a in minus:
            for b in minus:
                peaks.append((a, b))
        self.peaks_theta = np.array(peaks)          # (18, 2) in theta
        self.peaks_u = self.peaks_theta / THETA_MAX  # in unit cube
        self.M = len(self.peaks_u)
        self.ndim = 2
        self.paramnames = ['theta1', 'theta2']
        self.C = 5 * np.log(3.0)
        self.L_saddle = 5 * np.log(2.0)
        # window entry: gap between neighboring blobs = one blob radius,
        # computed along the diagonal from a peak to the saddle point
        d_saddle = np.sqrt(2) * np.pi  # half the diagonal peak distance
        d_entry = 2 * d_saddle / 3.0
        self._d_entry = optimize.brentq(
            lambda r: _loglike_scalar(r / np.sqrt(2), r / np.sqrt(2))
            - _loglike_scalar(d_entry / np.sqrt(2), d_entry / np.sqrt(2)),
            1e-3, d_saddle * 0.999)
        self.L_entry = _loglike_scalar(
            self._d_entry / np.sqrt(2), self._d_entry / np.sqrt(2))
        self._masses = None

    def loglike(self, v):
        v = np.asarray(v, dtype=float)
        t1 = v[..., 0] * THETA_MAX
        t2 = v[..., 1] * THETA_MAX
        return 5 * np.log(2 + np.cos(t1 / 2) * np.cos(t2 / 2))

    def mode_of_u(self, us):
        us = np.asarray(us)
        d = ((us[:, None, :2] - self.peaks_u[None, :, :]) ** 2).sum(axis=-1)
        return np.argmin(d, axis=1)

    def mode_of_v(self, vs):
        vs = np.asarray(vs)
        theta = vs[..., :2] * THETA_MAX
        d = ((theta[:, None, :] - self.peaks_theta[None, :, :]) ** 2) \
            .sum(axis=-1)
        return np.argmin(d, axis=1)

    def mode_masses(self, ndraw=2000000, seed=0):
        """Prior mass fraction of each mode's basin above L_entry (MC)."""
        if self._masses is not None:
            return self._masses
        rng = np.random.RandomState(seed)
        u = rng.uniform(size=(ndraw, 2))
        t = u * THETA_MAX
        logL = 5 * np.log(2 + np.cos(t[:, 0] / 2) * np.cos(t[:, 1] / 2))
        sel = logL > self.L_entry
        d = ((t[sel][:, None, :] - self.peaks_theta[None, :, :]) ** 2) \
            .sum(-1)
        mode = np.argmin(d, axis=1)
        masses = np.bincount(mode, minlength=self.M) / float(ndraw)
        self._masses = masses
        return masses



