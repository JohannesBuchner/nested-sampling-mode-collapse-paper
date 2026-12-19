import sys
sys.path.insert(0, '/mnt/playground/Downloads/mode-collapse/modesim')
sys.path.insert(0, '/mnt/playground/Downloads/tester/UltraNest-edit')
import os
import numpy as np
import analyze as az
from dynesty_eggbox import load_runs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from problems import Eggbox
import predict

os.chdir('/mnt/playground/Downloads/mode-collapse/modesim')

problem = Eggbox()
K = 200
variants = [('_dynesty', 'default bootstrap'),
            ('_dynesty_ef33', 'enlarge 3.33'),
            ('_dynesty_ef125', 'enlarge 1.25')]
fig, ax = plt.subplots(figsize=(5, 4))
out = []

# the paper's model (neutral walk / urn evaluated from the measured
# entry occupancies of the default runs), plotted first so it leads
# the legend
runs0 = load_runs(K, '_dynesty')
sgrid0 = np.arange(0, max(r['W'] for r in runs0))
s_max0 = max(r['W'] for r in runs0) - 1
init_states = np.array([r['cw'][0] for r in runs0
                        if (r['cw'][0] > 0).all()])
s_pred = np.unique(np.geomspace(1, max(2, s_max0), 60).astype(int))
urn = predict.pevol_m_urn(K, problem.M, s_pred, nreps=20000,
                          init_states=init_states, chunk=20000)
ax.plot(s_pred, urn, color='C3', lw=1.6, zorder=5,
        label="paper's model with measured live point ratio")

for tag, label in variants:
    runs = load_runs(K, tag)
    if not runs:
        print('MISSING:', tag)
        continue
    sgrid = np.arange(0, max(r['W'] for r in runs))
    s_max_obs = max(r['W'] for r in runs) - 1
    ev = []
    for r in runs:
        dead = (r['cw'] == 0).any(axis=1)
        idx = np.where(dead)[0]
        ev.append((int(idx[0]) if len(idx) else None, r['W']))
    ev = [(s, W) for s, W in ev if W > 0 and s != 0]
    n_cond = len(ev)
    sc = np.array([s if s is not None else 10**9 for s, W in ev])
    Ws = np.array([W for s, W in ev], dtype=float)
    smax = int(sgrid.max())

    def km(sub_sc, sub_W):
        surv = np.ones(smax + 2)
        s = 1.0
        col = np.sort(sub_sc[sub_sc < 10**8])
        cen = np.sort(sub_W[sub_sc >= 10**8])
        hist = np.bincount(sub_sc[sub_sc < 10**8].astype(int),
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
    pt = km(sc, Ws)[sgrid]
    v = sgrid <= s_max_obs
    st = max(1, v.sum() // 18)
    ax.plot(sgrid[v][::st], pt[v][::st], '-', lw=1.6, label=label)
    for x in (300, 1000, 3000):
        if x < len(pt) and urn is not None:
            out.append('%s K=%d P(lost by s=%d): measured %.3f  '
                       'model %.3f' % (label, K, x, pt[x],
                                       float(np.interp(x, s_pred, urn))))

ax.set_xscale('log')
ax.set_xlabel('iterations in the separated regime s')
ax.set_ylabel('P(lose $\\geq 1$ of 18 modes by s)')
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig('results/eggbox_enlarge_compare.pdf')
fig.savefig('results/eggbox_enlarge_compare.png', dpi=110)
print('wrote eggbox_enlarge_compare.pdf')
with open('results/eggbox_enlarge_summary.txt', 'w') as f:
    f.write('\n'.join(out) + '\n')
print('\n'.join(out))
