"""Evaluate a checkpoint on a fixed t/r grid in clean-latent space.

This is a distribution-independent screening metric: for a fixed batch of clean
latents and fixed noise, it measures how well the model predicts z0 at several
times t and interval endpoints r.  Unlike the training loss, it does not inherit
the candidate's own t/r sampling distribution, so checkpoints trained with
different time distributions can be compared directly.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from src.data import Data, construct_inputs_from_batch
from src.structs import EasyDict
from src.training.network_utils import load_snapshot
from src.utils.os_utils import construct_class_by_name


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch-index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--t-values', type=str, default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9')
    parser.add_argument('--batch-cache', type=str, default=None,
                        help='Fixed eval batch. Defaults to <out_dir>/eval_batch.pt.')
    return parser.parse_args()


def _to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return EasyDict({k: _to_device(v, device) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(v, device) for v in x)
    return x


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt_cfg = EasyDict(
        snapshot_path=args.ckpt,
        snapshot_dir=None,
        snapshot_exp_id=None,
        selection_metric=None,
        snapshot_iter=None,
        load_state=True,
        exp_cfg_path=None,
        use_ema=True,
        fsdp=False,
        convert_params_to_buffers=False,
        cfg_overwrites={},
        allow_missing_keys=False,
        allow_unexpected_keys=False,
        graceful_termination_when_missing=False,
        experiments_dir='experiments',
    )
    net, _, cfg = load_snapshot(ckpt_cfg, verbose=False, device=device)
    net = net.to(device).eval()

    data = None
    cache_path = args.batch_cache or os.path.join(os.path.dirname(os.path.abspath(args.out)), 'eval_batch.pt')
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location='cpu', weights_only=False)
        z0 = cached['z0'].to(device)
        z1 = cached['z1'].to(device)
        cond = _to_device(cached['cond'], device)
        print(f'Loaded fixed eval batch from {cache_path}', flush=True)
    else:
        data = Data.init_from_cfg(cfg.dataset)
        batch = None
        for idx, b in enumerate(data.iterator):
            if idx == args.batch_index:
                batch = b
                break
        x, cond = construct_inputs_from_batch(batch, use_x_cond=cfg.model.use_x_cond, device=device)

        loss_fn = construct_class_by_name(class_name=cfg.loss.target, cfg=cfg.loss).to(device)
        with torch.no_grad():
            z0 = loss_fn._maybe_encode(net, x, cond) # [b, 1, c, h, w], normalized
            torch.manual_seed(args.seed)
            z1 = torch.randn_like(z0)

        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save({'z0': z0.cpu(), 'z1': z1.cpu(), 'cond': _to_device(cond, 'cpu')}, cache_path)
        print(f'Saved fixed eval batch to {cache_path}', flush=True)

    v = z1 - z0

    t_values = [float(v) for v in args.t_values.split(',')]
    r_modes = {'r0': 0.0, 'rt': 1.0, 'r_half': 0.5}
    results = {'ckpt': args.ckpt, 't_values': t_values, 'modes': {}}

    for mode_name, r_scale in r_modes.items():
        per_t = []
        for t in t_values:
            t_tensor = torch.full((len(z0),), t, device=device)
            r_tensor = t_tensor * r_scale
            z_t = (1.0 - t) * z0 + t * z1

            with torch.no_grad():
                u, extra = net(
                    z_t, sigma=t_tensor, sigma_next=r_tensor,
                    return_extra_output=True,
                )
                x0_pred = None if extra is None else extra.get('x0_pred')
                if x0_pred is None:
                    x0_pred = z_t - t * u

            x0_mse = F.mse_loss(x0_pred.float(), z0.float()).item()
            u_mse = F.mse_loss(u.float(), v.float()).item()
            per_t.append({'t': t, 'x0_mse': x0_mse, 'u_mse': u_mse})
            print(f'{os.path.basename(args.ckpt)} {mode_name} t={t:.2f} '
                  f'x0_mse={x0_mse:.6f} u_mse={u_mse:.6f}', flush=True)

        results['modes'][mode_name] = {
            'per_t': per_t,
            'x0_mse_mean': sum(r['x0_mse'] for r in per_t) / len(per_t),
            'u_mse_mean': sum(r['u_mse'] for r in per_t) / len(per_t),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps({m: {'x0_mse_mean': v['x0_mse_mean'], 'u_mse_mean': v['u_mse_mean']}
                      for m, v in results['modes'].items()}, indent=2))


if __name__ == '__main__':
    main()
