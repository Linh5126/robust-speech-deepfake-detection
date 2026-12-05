"""Robust V2: paired clean/aug training with balanced transforms and consistency.

Uses the same original AASIST backbone as V1, no RADAR training/tuning.
Outputs are compatible with original run.py eval/radar commands.
"""
from __future__ import annotations
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .datasets import load_audio, pad_crop, subset_stratified
from .augmentation import apply
from .engine import build_model, seed_everything, seed_worker, predict_scores, loader, assert_model_finite
from .metrics import eer


TRANSFORM_GROUPS = {
    'noise': ('noise',),
    'reverb': ('reverb',),
    'codec': ('mp3', 'opus'),
    'channel': ('resample', 'bandwidth'),
    'gain': ('gain',),
}
# More balanced than sampling 7 transforms uniformly, with codec/channel
# explicitly represented, while retaining strong noise/reverb coverage.
GROUP_WEIGHTS = {'noise': .25, 'reverb': .25, 'codec': .20,
                 'channel': .20, 'gain': .10}


class BalancedAugmentation:
    def __init__(self, prob=.85, compose_prob=.12):
        if not (0 <= prob <= 1 and 0 <= compose_prob <= 1):
            raise ValueError('augmentation probabilities must be in [0,1]')
        self.prob = float(prob)
        self.compose_prob = float(compose_prob)
        self.groups = tuple(TRANSFORM_GROUPS)
        self.weights = tuple(GROUP_WEIGHTS[g] for g in self.groups)

    def __call__(self, waveform):
        x = np.asarray(waveform, dtype='float32').copy()
        if random.random() >= self.prob:
            return x
        group = random.choices(self.groups, weights=self.weights, k=1)[0]
        kind = random.choice(TRANSFORM_GROUPS[group])
        x = apply(x, kind, random)
        if random.random() < self.compose_prob:
            remaining = [g for g in self.groups if g != group]
            weights = [GROUP_WEIGHTS[g] for g in remaining]
            second = random.choices(remaining, weights=weights, k=1)[0]
            x = apply(x, random.choice(TRANSFORM_GROUPS[second]), random)
        if not np.isfinite(x).all() or len(x) != len(waveform):
            raise FloatingPointError('Nonfinite or length-mismatched augmented waveform')
        return np.ascontiguousarray(x, dtype='float32')


class PairedAudioDataset(Dataset):
    """Both views share the EXACT SAME cropped waveform; same target label."""
    def __init__(self, manifest, augment):
        self.df = manifest.reset_index(drop=True)
        self.aug = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        x = np.ascontiguousarray(pad_crop(load_audio(row.path), train=True), dtype='float32')
        xa = self.aug(x)
        y = 0 if int(row.fake) == 1 else 1  # official AASIST: 0 spoof, 1 real
        return torch.from_numpy(x.copy()), torch.from_numpy(xa.copy()), y, str(row.id)


def consistency_loss(clean_logits, aug_logits, temperature=2.0):
    """KL(stopgrad p(clean) || p(aug)); gradients flow through augmented view only.
    This is a regularizer on the two-class distribution, not a new architecture.
    """
    if temperature <= 0:
        raise ValueError('temperature must be >0')
    with torch.no_grad():
        target = F.softmax(clean_logits.detach() / temperature, dim=-1)
    log_p_aug = F.log_softmax(aug_logits / temperature, dim=-1)
    return F.kl_div(log_p_aug, target, reduction='batchmean') * (temperature ** 2)


def _save_atomic(path, model, optimizer, scheduler, epoch, best_eer, cfg):
    obj = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
           'scheduler': scheduler.state_dict(), 'epoch': int(epoch),
           'best_eer': float(best_eer), 'config': cfg,
           'architecture': 'AASIST original 297866 parameters; Robust V2 loss'}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_v2(asv, output, *, tag='robust_v2', epochs=15, run_epochs=2,
             batch_size=6, accum_steps=2, num_workers=2, lr=1e-4,
             seed=1234, max_train=0, max_dev=4000, aug_prob=.85,
             compose_prob=.12, cons_weight=.2, temperature=2.0,
             cons_warmup=3, resume=False, weight_decay=1e-4):
    if epochs <= 0 or run_epochs <= 0 or batch_size <= 0 or accum_steps <= 0:
        raise ValueError('epochs, run_epochs, batch_size, accum_steps must be >0')
    seed_everything(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(output) / 'experiments' / tag
    out.mkdir(parents=True, exist_ok=True)
    tr = subset_stratified(asv['train'], max_train, seed)
    dv = subset_stratified(asv['dev'], max_dev, seed)
    cfg = dict(tag=tag, epochs=epochs, batch_size=batch_size,
               accum_steps=accum_steps, num_workers=num_workers, lr=lr,
               weight_decay=weight_decay, seed=seed, max_train=max_train,
               max_dev=max_dev, aug_prob=aug_prob, compose_prob=compose_prob,
               cons_weight=cons_weight, temperature=temperature,
               cons_warmup=cons_warmup, init='scratch', precision='FP32',
               group_weights=GROUP_WEIGHTS)
    print(f'V2 train={len(tr)} dev={len(dv)}, device={device}, FP32; '
          f'input batch={batch_size} pairs, 2 views each, accum={accum_steps}', flush=True)
    model = build_model(device)
    nparam = sum(p.numel() for p in model.parameters())
    print('AASIST params:', nparam, flush=True)
    assert nparam == 297866, 'Unexpected model architecture; verify original source'
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 betas=(.9,.999), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=5e-6)
    # Same class weighting as baseline/V1; target labels 0=spoof,1=bonafide.
    counts = np.bincount((1-tr.fake.to_numpy()).astype(int), minlength=2).astype(float)
    class_w = counts.sum() / (2 * np.maximum(counts, 1))
    class_w /= class_w.mean()
    class_w = torch.tensor(class_w, device=device, dtype=torch.float32)
    dev_loader = loader(dv, batch=12, workers=num_workers, seed=seed)
    best, start = 1., 1
    last_path = out / 'last.pt'
    if resume:
        if not last_path.is_file():
            raise FileNotFoundError('No robust_v2/last.pt for resume: '+str(last_path))
        ck = torch.load(last_path, map_location=device, weights_only=False)
        assert ck.get('config') == cfg, 'Resume config mismatch: keep all parameters except RUN_EPOCHS fixed'
        model.load_state_dict(ck['model'])
        assert_model_finite(model, 'loaded Robust V2 checkpoint')
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        best, start = float(ck['best_eer']), int(ck['epoch'])+1
        print(f'RESUMED from epoch {start-1}, best dev EER={best*100:.3f}%', flush=True)
    else:
        if last_path.exists():
            raise FileExistsError('Existing V2 checkpoint; use RUN_MODE=resume or a new output dir')
        print('New V2 training from random initialization; V1 checkpoint not used', flush=True)
    (out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    end = min(epochs, start+run_epochs-1)
    print(f'Running epochs {start}..{end} of {epochs}', flush=True)
    if start > epochs:
        print('Training already completed')
        return out

    aug = BalancedAugmentation(aug_prob, compose_prob)
    for ep in range(start, end+1):
        # Epoch-deterministic sampling; continuation does not repeat epoch RNG.
        seed_everything(seed + 10007*ep)
        gen = torch.Generator().manual_seed(seed + 10007*ep)
        dl = DataLoader(PairedAudioDataset(tr, aug), batch_size=batch_size,
                        shuffle=True, num_workers=num_workers, worker_init_fn=seed_worker,
                        generator=gen, pin_memory=(device=='cuda'), drop_last=False,
                        persistent_workers=num_workers>0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {'loss':0., 'ce_clean':0., 'ce_aug':0., 'consistency':0.}
        seen, step_ct = 0, 0
        tic = time.time()
        ramp = min(1., ep/max(1,cons_warmup))
        for bi, (x, xa, y, ids) in enumerate(dl, 1):
            if not (torch.isfinite(x).all().item() and torch.isfinite(xa).all().item()):
                raise FloatingPointError(f'Nonfinite audio, epoch {ep} batch {bi}, ids {list(ids)[:4]}')
            b = len(y)
            inputs = torch.cat([x,xa], dim=0).to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, z = model(inputs)
            if not torch.isfinite(z).all().item():
                raise FloatingPointError(f'Nonfinite V2 logits, epoch={ep} batch={bi}')
            zclean, zaug = z[:b],z[b:]
            lc = F.cross_entropy(zclean, y, weight=class_w)
            la = F.cross_entropy(zaug, y, weight=class_w)
            lk = consistency_loss(zclean, zaug, temperature)
            loss = .5*(lc+la) + cons_weight*ramp*lk
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f'Nonfinite loss, epoch={ep} batch={bi}')
            (loss/accum_steps).backward()
            if bi % accum_steps == 0 or bi == len(dl):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_ct += 1
            for k,v in [('loss',loss),('ce_clean',lc),('ce_aug',la),('consistency',lk)]:
                totals[k] += float(v.detach())*b
            seen+=b
            if bi % 500 == 0:
                print(f'  epoch={ep} pairs={seen:,} steps={step_ct:,} '
                      f'loss={totals["loss"]/seen:.4f} cons={totals["consistency"]/seen:.4f}',
                      flush=True)
        assert_model_finite(model, f'V2 epoch={ep}')
        scheduler.step()
        dscores = predict_scores(model, dev_loader, device)
        val_eer, _ = eer(dscores.fake, dscores.score)
        if not np.isfinite(val_eer):
            raise ValueError('Cannot compute finite dev EER')
        new_best = val_eer < best
        if new_best:
            best=val_eer
            _save_atomic(out/'best.pt',model,optimizer,scheduler,ep,best,cfg)
        _save_atomic(out/'last.pt',model,optimizer,scheduler,ep,best,cfg)
        rec = {'epoch':ep, 'train_loss':totals['loss']/seen,
               'ce_clean':totals['ce_clean']/seen,
               'ce_aug':totals['ce_aug']/seen,
               'consistency_kl':totals['consistency']/seen,
               'effective_lambda':cons_weight*ramp,
               'dev_subset_eer_pct':val_eer*100.,
               'best_dev_subset_eer_pct':best*100.,
               'lr':optimizer.param_groups[0]['lr'],
               'train_seconds':round(time.time()-tic,1),
               'train_n':len(tr), 'dev_n':len(dv), 'optimizer_steps':step_ct}
        history=out/'history.csv'
        with history.open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rec.keys())
            if f.tell()==0: writer.writeheader()
            writer.writerow(rec)
        print(f'epoch {ep}/{epochs}: loss={rec["train_loss"]:.4f} '
              f'dev_EER={val_eer*100:.3f}% best={best*100:.3f}% '
              f'sec={rec["train_seconds"]}',flush=True)
    return out
