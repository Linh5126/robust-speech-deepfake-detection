"""Train/validate AASIST for bonafide (class 1) versus spoof (class 0)."""
from __future__ import annotations
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .aasist import Model, AASIST_CONFIG
from .datasets import AudioDataset, subset_stratified
from .augmentation import RobustAugment
from .metrics import eer, score_summary


def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(df, batch, workers, train=False, aug=None, crops=1, seed=1234):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(AudioDataset(df, train=train, augment=aug, crops=crops),
                      batch_size=batch, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=(workers > 0))


def device_name():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def build_model(device):
    return Model(AASIST_CONFIG).to(device)


def assert_model_finite(model, context):
    """Raise before EER / checkpoint if a parameter or BN running buffer is poisoned."""
    for kind, items in (("parameter", model.named_parameters()),
                        ("buffer", model.named_buffers())):
        for name, value in items:
            if torch.is_floating_point(value) and not torch.isfinite(value).all().item():
                raise FloatingPointError(
                    f'Numerical divergence: non-finite {kind} {name} ({context}). '
                    'Do NOT use this checkpoint; restart with FP32 training.')


def spoof_logits(logits):
    # Official AASIST convention: class 0 spoof, class 1 bonafide.
    return logits[:, 0] - logits[:, 1]


@torch.inference_mode()
def predict_scores(model, data_loader, device='cuda'):
    model.eval()
    assert_model_finite(model, 'start of prediction')
    rows = []
    for i, (x, y, ids) in enumerate(data_loader):
        x = x.to(device, non_blocking=True)
        if x.ndim == 3:
            bs, crops, cut = x.shape
            _, z = model(x.reshape(bs*crops, cut))
            z = z.reshape(bs, crops, 2).mean(dim=1)
        else:
            _, z = model(x)
        if not torch.isfinite(z).all().item():
            bad = (~torch.isfinite(z).all(dim=1)).nonzero(as_tuple=False).flatten().tolist()
            examples = [str(ids[j]) for j in bad[:5]]
            raise FloatingPointError(
                f'Non-finite AASIST logits during prediction, batch={i+1}, IDs={examples}. '
                'The model is numerically unstable; EER cannot be calculated. '
                'Train with FP32 and inspect these samples if it persists.')
        s = spoof_logits(z).float().cpu().numpy()
        for id_, label, score in zip(ids, y.tolist(), s.tolist()):
            rows.append((id_, int(label == 0), float(score)))
        if (i+1) % 250 == 0:
            print(f'  predict batches={i+1} audio={len(rows):,}', flush=True)
    return pd.DataFrame(rows, columns=['id', 'fake', 'score'])


def checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
               epoch=0, best_eer=1., config=None):
    record = {'model': model.state_dict(), 'epoch': epoch,
              'best_eer': best_eer, 'config': config or {},
              'architecture': 'AASIST original 297866 parameters'}
    if optimizer is not None:
        record['optimizer'] = optimizer.state_dict()
        record['scheduler'] = scheduler.state_dict()
        record['scaler'] = scaler.state_dict()
    tmp = str(path) + '.tmp'
    torch.save(record, tmp)
    os.replace(tmp, path)


def restore(path, device, model=None):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = model or build_model(device)
    model.load_state_dict(ckpt['model'])
    return model, ckpt


def train(asv_manifests, out_dir, tag='baseline', epochs=15, batch_size=12,
          workers=2, lr=1e-4, weight_decay=1e-4, seed=1234,
          max_train=0, dev_limit=4000, augment_kinds='noise,resample,bandwidth,reverb,gain,mp3,opus',
          resume=True, aug_prob=.8, run_epochs=0):
    seed_everything(seed)
    if not torch.cuda.is_available():
        print('WARNING: no GPU; training on CPU can be slow.')
    out_dir = Path(out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(tag=tag, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
                  max_train=max_train, dev_limit=dev_limit, augment_kinds=augment_kinds,
                  aug_prob=aug_prob, model_config=AASIST_CONFIG)
    # Store the completed run configuration only after validating resume compatibility.
    dev = subset_stratified(asv_manifests['dev'], dev_limit, seed)
    tr = subset_stratified(asv_manifests['train'], max_train, seed)
    aug = RobustAugment(augment_kinds, aug_prob) if tag != 'baseline' else None
    print(f'EXPERIMENT {tag}: train={len(tr)} dev_selection={len(dev)}; augment={bool(aug)}')
    dl_train = loader(tr, batch_size, workers, train=True, aug=aug, seed=seed)
    dl_dev = loader(dev, batch_size, workers, seed=seed)
    device = device_name()
    net = build_model(device)
    print('Parameters:', sum(p.numel() for p in net.parameters()), 'device:', device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9,.999),
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=5e-6)
    # Weigh the minority genuine class; class0=spoof, class1=bonafide.
    counts = np.bincount((1 - tr.fake.to_numpy()).astype(int), minlength=2).astype('float64')
    class_weights = (counts.sum() / (2 * np.maximum(counts, 1)))
    class_weights /= class_weights.mean()
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    # IMPORTANT: FP16 can overflow in AASIST pairwise Graph Attention operations.
    # Official AASIST training uses standard floating point; keep all training in FP32.
    # A T4 has no native BF16 support. Disable autocast and GradScaler by design.
    amp = False
    print('Numerical mode: full FP32 (autocast disabled, GradScaler disabled)', flush=True)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    start, best = 1, 1.0
    last = out_dir / 'last.pt'
    if resume and last.exists():
        net, ck = restore(last, device, net)
        assert_model_finite(net, 'loaded last.pt')
        if ck.get('config', {}).get('tag') != tag:
            raise ValueError('Resume experiment tag mismatch')
        immutable = ('epochs', 'batch_size', 'lr', 'seed', 'max_train', 'dev_limit', 'aug_prob')
        if tag != 'baseline':
            immutable += ('augment_kinds',)
        for field in immutable:
            previous = ck.get('config', {}).get(field)
            if previous != config[field]:
                raise ValueError(f'Resume config mismatch {field}: checkpoint={previous!r}, current={config[field]!r}. ' 
                                 'Use the same training configuration across notebook versions.')
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start, best = ck['epoch'] + 1, ck['best_eer']
        print(f'Resuming epoch {start}, best selection EER {best*100:.3f}%')
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    if run_epochs < 0:
        raise ValueError('run_epochs must be >= 0')
    end = min(epochs, start + run_epochs - 1) if run_epochs else epochs
    print(f'Running epochs {start}..{end} of {epochs} in this session (run_epochs={run_epochs or "all"})', flush=True)
    for epoch in range(start, end + 1):
        net.train()
        running, seen, began = 0., 0, time.time()
        for batch_idx, (x, y, ids) in enumerate(dl_train, start=1):
            if not torch.isfinite(x).all().item():
                raise FloatingPointError(f'Non-finite INPUT at epoch={epoch}, batch={batch_idx}, ids={list(ids)[:5]}')
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # Full-precision forward/backward, including graph attention.
            _, logits = net(x)
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError(
                    f'Non-finite TRAIN logits at epoch={epoch}, batch={batch_idx}, '
                    f'ids={list(ids)[:5]}. Stop before poisoning optimizer state.')
            loss = F.cross_entropy(logits, y, weight=weights)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f'Non-finite loss at epoch={epoch}, batch={batch_idx}, ids={list(ids)[:5]}')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            seen += len(x)
            running += float(loss.item()) * len(x)
            if batch_idx % 250 == 0:
                print(f'  epoch={epoch} train_batches={batch_idx} samples={seen:,} '
                      f'loss={running/seen:.5f} grad_norm={float(grad_norm):.3f}', flush=True)
        assert_model_finite(net, f'after training epoch={epoch}')
        scheduler.step()
        scores = predict_scores(net, dl_dev, device)
        val_eer, _ = eer(scores.fake, scores.score)
        if not np.isfinite(val_eer):
            raise ValueError('Validation EER undefined: need real and fake in development set')
        improved = val_eer < best
        if improved:
            best = val_eer
            checkpoint(out_dir / 'best.pt', net, epoch=epoch, best_eer=best, config=config)
        checkpoint(last, net, optimizer, scheduler, scaler, epoch, best, config)
        line = {'epoch': epoch, 'train_loss': running / seen, 'dev_subset_eer_pct': val_eer * 100,
                'best_dev_subset_eer_pct': best * 100, 'lr': optimizer.param_groups[0]['lr'],
                'train_seconds': round(time.time() - began, 1), 'train_n': len(tr), 'dev_n': len(dev)}
        csv_file = out_dir / 'history.csv'
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=line.keys())
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(line)
        print(f'epoch {epoch:>3}/{epochs}: loss={line["train_loss"]:.4f}, dev_subset_EER={val_eer*100:.3f}% '
              f'best={best*100:.3f}% sec={line["train_seconds"]:.1f} {"*" if improved else ""}', flush=True)
    return out_dir / 'best.pt'


def evaluate(model_path, manifest, batch_size=12, workers=2, crops=1,
             out_dir=None, calibration=None, limit=0, seed=1234, name='eval'):
    seed_everything(seed)
    device = device_name()
    net, _ = restore(model_path, device)
    df = subset_stratified(manifest, limit, seed)
    dl = loader(df, batch_size, workers, crops=crops, seed=seed)
    scores = predict_scores(net, dl, device)
    if len(scores) != len(df):
        raise ValueError('Prediction count mismatch')
    summary = score_summary(scores.fake, scores.score, threshold=calibration)
    summary.update(model_path=str(model_path), dataset=name, crops=crops,
                   subset=(len(df) != len(manifest)))
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df_meta = df.drop(columns=['fake'], errors='ignore')
        scores = scores.merge(df_meta.drop(columns=['path'], errors='ignore'), on='id', how='left', validate='one_to_one')
        scores.to_csv(out_dir / f'{name}_scores.csv', index=False)
        (out_dir / f'{name}_metrics.json').write_text(json.dumps(summary, indent=2))
        if 'language' in scores:
            by_lang = {}
            for language, sub in scores.groupby('language'):
                by_lang[language] = score_summary(sub.fake, sub.score, calibration)
            (out_dir / f'{name}_languages.json').write_text(json.dumps(by_lang, indent=2))
            pd.DataFrame.from_dict(by_lang, orient='index').rename_axis('language').to_csv(out_dir / f'{name}_languages.csv')
    print(json.dumps(summary, indent=2), flush=True)
    return scores, summary
