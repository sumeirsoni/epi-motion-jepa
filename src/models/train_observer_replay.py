"""Resume the author frame-Epi model with matched or independently resampled observer wood."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import stable_pretraining as spt
from omegaconf import OmegaConf, open_dict

ROOT = Path(os.environ['STABLEWM_HOME']).resolve()
DIAG = Path(__file__).resolve().parent
OUT = Path(os.environ['CAUSAL_OUT'])
BRANCH = os.environ['BRANCH']
assert BRANCH == 'clean_observer'
SMOKE = os.environ.get('SMOKE') == '1'
sys.path[:0] = [str(DIAG), os.environ['MOTIONJEPA_REPO']]
import train as author
import frame_epi_train as epi
from wood_augmentation import IMAGENET_MEAN, IMAGENET_STD, add_static_episode_wood_torch

if not OmegaConf.has_resolver('eval'):
    OmegaConf.register_new_resolver('eval', eval)
run = Path(os.environ['PUSHT_FRAME_EPI_RUN'])
cfg = OmegaConf.load(run / 'config.yaml')
checkpoint = run / 'checkpoints/epoch_epoch=0001.ckpt'
resume_checkpoint = Path(os.environ['PUSHT_RESUME_CHECKPOINT'])
calibration = json.loads((run / 'frame-epi-calibration.json').read_text())
assert calibration['beta_z'] == 0.1
assert abs(calibration['S0'] - 121.20724658176451) < 1e-10
epi.state['s0'] = calibration['S0']
author.z_sigreg_loss = epi.frame_sigreg_replacement
state = {'pool': None, 'expected': None, 'observer': None, 'audit': False,
         'rows': [], 'rolling': hashlib.sha256(), 'steps': 0}
crop_rng = np.random.default_rng(902101)
original_split = spt.data.random_split

def capture_split(dataset, *args, **kwargs):
    parts = original_split(dataset, *args, **kwargs)
    subset = parts[0]
    assert subset.dataset is dataset and hasattr(dataset, 'clip_indices')
    episode_col = np.asarray(dataset.get_col_data('episode_idx')).reshape(-1)
    episode_for_position = episode_col[np.asarray(dataset.offsets, dtype=np.int64)]
    clip_episode = np.fromiter((dataset.clip_indices[i][0] for i in subset.indices),
                               dtype=np.int64, count=len(subset))
    state['pool'] = np.asarray(episode_for_position[clip_episode], dtype=np.int64)
    assert len(state['pool']) == len(subset) and len(np.unique(state['pool'])) > 1
    if not SMOKE:
        np.save(OUT / 'observer-episode-pool.npy', state['pool'])
    print('OBSERVER_POOL', json.dumps({'training_clips':len(subset),
          'unique_episode_ids':int(np.unique(state['pool']).size),
          'sha256':hashlib.sha256(state['pool'].tobytes()).hexdigest(),
          'sampling':'independent with replacement, uniform over training clip positions'}), flush=True)
    return parts
spt.data.random_split = capture_split

def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def model_hash(module):
    h = hashlib.sha256()
    for name, p in module.model.state_dict().items():
        h.update(name.encode()); h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def state_hash(value):
    h = hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            h.update(b'tensor'); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode())
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
        elif isinstance(v, dict):
            h.update(b'dict')
            for k in sorted(v, key=lambda x: str(x)):
                visit(k); visit(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b'list')
            for item in v: visit(item)
        else:
            h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()

def gradient_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    squares = [g.detach().float().square().sum() for g in grads if g is not None]
    return float(torch.sqrt(torch.stack(squares).sum()).cpu())

def capture_encoder(pixels, episode_idx, wood_cfg):
    result = add_static_episode_wood_torch(pixels, episode_idx, wood_cfg)
    if state['audit']:
        assert torch.equal(result, state['expected']), 'actual encoder input differs from expected'
        mean = IMAGENET_MEAN.to(pixels.device, pixels.dtype).view(1, 1, 3, 1, 1)
        std = IMAGENET_STD.to(pixels.device, pixels.dtype).view(1, 1, 3, 1, 1)
        mask = ((pixels * std + mean) >= float(wood_cfg.white_threshold) / 255).all(dim=2)
        difference = (result != state['observer']).any(dim=2)
        assert not bool((difference & ~mask).any()), 'observer foreground differs'
        state['row'].update(encoder_pixels_sha256=sha(result),
                            observer_pixels_sha256=sha(state['observer']),
                            changed_background_pixels=int((difference & mask).sum()),
                            changed_foreground_pixels=int((difference & ~mask).sum()))
        assert torch.equal(pixels, state['observer']), 'observer is not the same clean input frame'
        rowwise = (difference & ~mask).flatten(2).any(dim=2)
        assert not bool(rowwise.any()), 'foreground or frame alignment differs'
        state['row']['aligned_frames'] = int(rowwise.numel())
        state['row']['clean_pixels_sha256'] = sha(pixels)
    return result
author.add_static_episode_wood_torch = capture_encoder

def forward(module, batch, stage, cfg):
    train = stage in ('fit', 'train')
    pixels = batch['pixels']
    ids_tensor = batch.get('episode_idx', batch.get('ep_idx'))
    ids = np.asarray(ids_tensor.detach().cpu()).reshape(len(pixels), -1)
    assert np.all(ids == ids[:, :1]), 'clip crosses episode boundary'
    audit = train and (state['steps'] < 3 or state['steps'] % 1000 == 0)
    if train:
        for key in ('episode_idx', 'action', 'proprio', 'state'):
            value = batch[key].detach().contiguous().cpu().numpy()
            state['rolling'].update(key.encode()); state['rolling'].update(value.tobytes())
    observer_ids = ids[:, 0]
    observer = pixels
    if audit:
        row = {'batch_index':state['steps'], 'global_step':int(module.global_step),
               'episode_ids_sha256':sha(ids_tensor), 'actions_sha256':sha(batch['action']),
               'observer_ids_sha256':hashlib.sha256(np.asarray(observer_ids).tobytes()).hexdigest(),
               'observer_condition':'clean_pixels'}
        if state['steps'] == 0:
            row['initial_model_sha256'] = model_hash(module)
            row['torch_cpu_rng_sha256'] = sha(torch.get_rng_state())
            row['torch_cuda_rng_sha256'] = sha(torch.cuda.get_rng_state())
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            optim = module.optimizers()
            optim = getattr(optim, 'optimizer', optim)
            actual_opt_hash = state_hash(optim.state_dict())
            saved_opt_hash = state_hash(saved['optimizer_states'][0])
            scheduler = module.lr_schedulers()
            actual_sched_hash = state_hash(scheduler.state_dict())
            saved_sched_hash = state_hash(saved['lr_schedulers'][0])
            assert actual_opt_hash == saved_opt_hash, 'optimizer differs from checkpoint'
            assert actual_sched_hash == saved_sched_hash, 'scheduler differs from checkpoint'
            assert saved['global_step'] == module.global_step == 55734
            row.update(optimizer_state_sha256=actual_opt_hash, scheduler_state_sha256=actual_sched_hash,
                       learning_rate=float(optim.param_groups[0]['lr']))
            del saved
        state.update(row=row, observer=observer, audit=True,
                     expected=add_static_episode_wood_torch(pixels, ids_tensor, cfg.wood))
    epi.state.update(pixels=observer, stage=stage, module=module)
    try:
        result = epi.original_forward(module, batch, stage, cfg)
        assert torch.isfinite(result['loss']).all()
        if audit and state['steps'] == 0:
            backbone = list(module.model.encoder.parameters())
            row['prediction_backbone_gradient_norm'] = gradient_norm(float(cfg.loss.weights.prediction) * result['loss_prediction'], backbone)
            row['weighted_epi_backbone_gradient_norm'] = gradient_norm(float(cfg.loss.weights.sigreg) * result['loss_sigreg_z'], backbone)
            row['epi_signed_weighted_loss'] = float((float(cfg.loss.weights.sigreg) * result['loss_sigreg_z']).detach())
        if audit:
            state['rows'].append(row)
            print('BATCH_AUDIT', json.dumps(row), flush=True)
        if train:
            state['steps'] += 1
        return result
    finally:
        epi.state.update(pixels=None, stage=None, module=None)
        state.update(audit=False, expected=None, observer=None)

def main():
    author.lejepa_forward = forward
    seed = 8675309
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    epi.reservoir = epi.Reservoir(width=192, seed=4000).eval().cuda()
    OUT.mkdir(parents=True, exist_ok=True)
    with open_dict(cfg):
        cfg.resume.enabled = True
        cfg.resume.run_dir = str(OUT)
        cfg.resume.checkpoint_path = str(resume_checkpoint)
        cfg.trainer.max_epochs = 3
        if SMOKE:
            cfg.trainer.max_steps = 55737
            cfg.trainer.limit_val_batches = 0
        cfg.validation.enable_epoch_eval_placeholder = False
        cfg.logging.save_code_snapshot = False
    print('REPLAY_CONFIGURATION', json.dumps({'branch':BRANCH, 'smoke':SMOKE,
          'checkpoint':str(checkpoint), 'resume_checkpoint':str(resume_checkpoint), 'starting_global_step':55734,
          'S0':calibration['S0'], 'beta_z':epi.beta, 'seed':seed,
          'observer_input':'clean frames', 'historical_rng_available':False,
          'note':'Only the copied checkpoint loop counters were fixed; model and optimizer/scheduler state come from the original. Separate replay RNG; original end-of-epoch CEM callback disabled; original validation retained outside smoke.'}), flush=True)
    author.run.__wrapped__(cfg)
    report = {'branch':BRANCH, 'smoke':SMOKE, 'batch_count':state['steps'],
              'batch_sequence_sha256':state['rolling'].hexdigest(), 'audits':state['rows']}
    (OUT / 'training-audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print('TRAINING_AUDIT', json.dumps({'branch':BRANCH, 'smoke':SMOKE,
          'batch_count':state['steps'], 'batch_sequence_sha256':state['rolling'].hexdigest()}), flush=True)

if __name__ == '__main__':
    main()
