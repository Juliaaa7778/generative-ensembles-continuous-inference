"""Add midpoint FA anchors while preserving all previously trained proposals."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

SOURCE = (_PortablePath(__file__).resolve().parents[3] / "experiments") / 'flash_van/KCM_SCGF_demo'
sys.path.insert(0, str(SOURCE))
from neural_proposal import KCMRules, LogHNet, simulate
from train_neural import variational_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', default='')
    ap.add_argument('--steps', type=int, default=480)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--device', default='cuda:5')
    ap.add_argument('--seed', type=int, default=20261024)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    old = np.asarray(ck['anchors'], dtype=float)
    midpoint = (old[:8] + old[1:9]) / 2
    anchors = np.sort(np.concatenate((old, midpoint)))
    assert len(old) == 13 and len(anchors) == 21
    old_rows = np.searchsorted(anchors, old)
    new_rows = np.searchsorted(anchors, midpoint)
    config = ck['args']
    net = LogHNet(config['L'], len(anchors), config['width'], config['depth']).to(args.device)
    old_net = LogHNet(config['L'], len(old), config['width'], config['depth']).to(args.device)
    old_net.load_state_dict(ck['state'])
    state = net.state_dict()
    for key, value in old_net.state_dict().items():
        if key != 'emb.weight':
            state[key] = value.clone()
    embedding = state['emb.weight']
    embedding[old_rows] = old_net.emb.weight.data
    for row, left in zip(new_rows, range(8)):
        embedding[row] = (old_net.emb.weight.data[left] + old_net.emb.weight.data[left + 1]) / 2
    net.load_state_dict(state)
    if args.resume:
        resumed = torch.load(args.resume, map_location=args.device, weights_only=False)
        np.testing.assert_array_equal(resumed['anchors'], anchors)
        net.load_state_dict(resumed['state'])
    original_embeddings = net.emb.weight.data[old_rows].clone()
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name == 'emb.weight')
    opt = torch.optim.Adam([net.emb.weight], lr=args.lr)
    rules = KCMRules(config['L'], config['model'], config['c'], args.device)
    history = []

    def save(step):
        assert torch.equal(net.emb.weight.data[old_rows], original_embeddings)
        record = dict(ck)
        record.update(state=net.state_dict(), anchors=anchors, added_midpoint_steps=step,
                      parent_checkpoint=str(Path(args.checkpoint).resolve()),
                      midpoint_training=vars(args))
        torch.save(record, out / f'checkpoint_{step:04d}.pt')
        (out / 'training_history.json').write_text(json.dumps(history))

    save(0)
    for step in range(args.steps):
        row = int(new_rows[step % len(new_rows)])
        s = float(anchors[row])
        path = simulate(net, rules, torch.tensor(row, device=args.device), s,
                        config['t'], args.batch, args.device)
        loss, F = variational_loss(net, rules, path, row, s)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step + 1}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([net.emb.weight], 1.0)
        opt.step()
        with torch.no_grad():
            net.emb.weight.data[old_rows] = original_embeddings
        history.append({'step': step + 1, 'anchor': row, 's': s,
                        'bound': -float(F.mean()) / config['t']})
        if (step + 1) % 80 == 0:
            save(step + 1)
            print(f'completed {step + 1}/{args.steps}', flush=True)
    print('MIDPOINT_TRAINING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
