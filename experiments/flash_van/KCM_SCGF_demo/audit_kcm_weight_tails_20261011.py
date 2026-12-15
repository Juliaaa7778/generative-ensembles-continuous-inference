from pathlib import Path as _PortablePath  # repository-relative execution
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

root = (_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo/results_neural_denser_20261011'
records = []
for seed in (20261031, 20261032, 20261033):
    folder = root/f'large_seed_{seed}'
    pool = np.load(folder/'trajectory_pool.npz')
    results = np.loadtxt(folder/'main_results.txt')
    logq = logsumexp(pool['G'], axis=1)-np.log(pool['G'].shape[1])
    for s in np.unique(np.r_[-1., -.8125, -.0625, results[np.argmin(results[:,6]),0]]):
        lw = pool['lp0']-s*pool['K']-logq
        prob = np.exp(lw-logsumexp(lw))
        second = prob**2/(prob**2).sum()
        order = np.argsort(prob)[::-1]
        records.append(dict(seed=seed,s=float(s),
            uniform_ess=float(1/(prob**2).sum()/len(lw)),
            maximum_normalized_weight=float(prob[order[0]]),
            largest_weight_second_moment_share=float(second[order[0]]),
            top10_second_moment_share=float(second[order[:10]].sum()),
            largest_weight_origin_s=float(pool['anchors'][pool['origin'][order[0]]]),
            largest_weight_activity=float(pool['K'][order[0]])))
(root/'tail_audit.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
