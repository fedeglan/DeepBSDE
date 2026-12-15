"""Benchmark: forward Deep BSDE vs Monte Carlo (max-call, d=10/50/100) and vs a finite-difference
reference for the nonlinear differential-rates case (d=1). Writes benchmarks/results.json.
Usage: python benchmarks/run_benchmark.py [--epochs 2000] [--seeds 0 1] [--quick]"""
import argparse, json, platform, time, os
import numpy as np, torch
from deepbsde import MaxCall, DifferentialRates, ForwardSolver, reference

p = argparse.ArgumentParser()
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
p.add_argument('--dims', type=int, nargs='+', default=[10, 50, 100])
p.add_argument('--mc-paths', type=int, default=2_000_000)
p.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'results.json'))
a = p.parse_args()
torch.set_num_threads(1)   # fastest on CPU for these small matmuls (measured)

N, T, R, SIG, X0, K, RHO = 20, 1.0, 0.05, 0.2, 100.0, 100.0, 0.0
meta = dict(machine=platform.platform(), cpu=platform.processor() or platform.machine(),
            torch=torch.__version__, numpy=np.__version__, threads=1, epochs=a.epochs,
            batch_size=256, time_steps=N, hidden='d+10 x2', lr='3e-2 (Y0: x10), x0.1 at 50% and 80%',
            seeds=a.seeds, mc_paths=a.mc_paths, mc_seed=123)
res = {'meta': meta, 'maxcall': [], 'nonlinear': []}
time_grid = np.linspace(0, T, N + 1)

for d in a.dims:
    mc, hw = reference.mc_price(reference.maxcall_payoff(K), d, T, R, SIG, X0, rho=RHO, n=a.mc_paths)
    runs = []
    for seed in a.seeds:
        eq = MaxCall(d, time_grid, X0, R, SIG, RHO, R, K, seed=seed)
        s = ForwardSolver(eq, [d, d + 10, d + 10, d], epochs=a.epochs, batch_size=256,
                          y0_range=(0.0, 100.0), seed=seed)
        out = s.solve()
        runs.append(dict(seed=seed, y0=out['y0'], runtime=out['runtime'],
                         rel_err=abs(out['y0'] - mc) / mc))
        print(f"maxcall d={d} seed={seed} y0={out['y0']:.4f} mc={mc:.4f}+-{hw:.4f} "
              f"rel_err={runs[-1]['rel_err']:.4%} t={out['runtime']:.0f}s", flush=True)
    res['maxcall'].append(dict(d=d, mc=mc, mc_hw=hw, runs=runs))
    json.dump(res, open(a.out, 'w'), indent=1)

# Nonlinear: differential rates (Bergman), T=0.5, call spread on the max.
Tn = 0.5; tg = np.linspace(0, Tn, N + 1)
t0 = time.time(); fd = reference.differential_rates_fd_1d(T=Tn); fd_t = time.time() - t0
print(f"FD reference d=1: {fd:.4f} ({fd_t:.0f}s)", flush=True)
for d, ref in [(1, fd), (100, None)]:
    runs = []
    for seed in a.seeds:
        eq = DifferentialRates(d, tg, seed=seed)
        s = ForwardSolver(eq, [d, d + 10, d + 10, d], epochs=a.epochs, batch_size=256,
                          y0_range=(0.0, 50.0), seed=seed)
        out = s.solve()
        r = dict(seed=seed, y0=out['y0'], runtime=out['runtime'])
        if ref: r['rel_err'] = abs(out['y0'] - ref) / ref
        runs.append(r)
        print(f"diffrates d={d} seed={seed} y0={out['y0']:.4f} ref={ref} t={out['runtime']:.0f}s", flush=True)
    res['nonlinear'].append(dict(d=d, ref=ref, ref_method='explicit finite differences (1-d PDE)' if ref else None, runs=runs))
    json.dump(res, open(a.out, 'w'), indent=1)
