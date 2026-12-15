"""Reads results.json -> results.md (table) and results.png (rel. error and runtime vs d)."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
here = os.path.dirname(__file__)
r = json.load(open(os.path.join(here, 'results.json')))
L = ["| Case | d | Reference | Deep BSDE Y0 (per seed) | Rel. error (mean) | Runtime s (mean) |", "|---|---|---|---|---|---|"]
D, E, Emax, Emin, RT = [], [], [], [], []
for c in r['maxcall']:
    ys = [x['y0'] for x in c['runs']]; es = [x['rel_err'] for x in c['runs']]; rt = np.mean([x['runtime'] for x in c['runs']])
    L.append(f"| Max-call | {c['d']} | MC {c['mc']:.4f} ± {c['mc_hw']:.4f} (95% CI) | {', '.join(f'{y:.4f}' for y in ys)} | {np.mean(es):.2%} | {rt:.0f} |")
    D.append(c['d']); E.append(np.mean(es)); Emin.append(min(es)); Emax.append(max(es)); RT.append(rt)
for c in r['nonlinear']:
    ys = [x['y0'] for x in c['runs']]; rt = np.mean([x['runtime'] for x in c['runs']])
    if c['ref']:
        es = [x['rel_err'] for x in c['runs']]
        L.append(f"| Differential rates | {c['d']} | FD {c['ref']:.4f} | {', '.join(f'{y:.4f}' for y in ys)} | {np.mean(es):.2%} | {rt:.0f} |")
    else:
        L.append(f"| Differential rates | {c['d']} | none (no cheap reference) | {', '.join(f'{y:.4f}' for y in ys)} | n/a | {rt:.0f} |")
open(os.path.join(here, 'results.md'), 'w').write("\n".join(L) + "\n")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].errorbar(D, np.array(E) * 100, yerr=[(np.array(E) - Emin) * 100, (Emax - np.array(E)) * 100], marker='o', capsize=3)
ax[0].set_xscale('log'); ax[0].set_xlabel('dimension d'); ax[0].set_ylabel('relative error vs MC (%)'); ax[0].set_title('Max-call: accuracy (min/mean/max over seeds)')
ax[1].plot(D, RT, marker='o'); ax[1].set_xscale('log'); ax[1].set_xlabel('dimension d'); ax[1].set_ylabel('training time (s)'); ax[1].set_title('Runtime (CPU, 1 thread)')
for a in ax: a.set_xticks(D); a.set_xticklabels(D)
plt.tight_layout(); plt.savefig(os.path.join(here, 'results.png'), dpi=150)
print("\n".join(L))
