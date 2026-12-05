#!/usr/bin/env python3
"""CLI for Kaggle T4: prepare, train, evaluate, controlled tests, RADAR and demo."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.datasets import (build_asvspoof_manifests, build_radar_manifest,
                          unpack_if_needed, AudioDataset, subset_stratified,
                          pad_crop, load_audio)
from src.augmentation import apply, TRANSFORMS
from src.engine import train, evaluate, restore, loader, predict_scores, device_name
from src.metrics import score_summary
from src.report import compare, plot_history, roc_plot


def args_parser():
    p = argparse.ArgumentParser('Robust AASIST for CS431')
    p.add_argument('command', choices=['prepare', 'train', 'eval', 'controlled', 'radar', 'demo', 'report'])
    p.add_argument('--asv-root', default='/kaggle/input/asvspoof-2019-la')
    p.add_argument('--radar-root', default='/kaggle/input/radar-2026')
    p.add_argument('--radar-language', default='', help='e.g. VI for language-only RADAR evaluation')
    p.add_argument('--output', default='/kaggle/working/robust_aasist_outputs')
    p.add_argument('--experiment', default='baseline')
    p.add_argument('--model', default='')
    p.add_argument('--audio', default='')
    p.add_argument('--split', choices=['dev', 'eval'], default='eval')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--run-epochs', type=int, default=0, help='Maximum additional epochs in this Kaggle version; 0=until target')
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-train', type=int, default=0)
    p.add_argument('--max-dev', type=int, default=4000)
    p.add_argument('--max-eval', type=int, default=0)
    p.add_argument('--crops', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--augment', default='noise,resample,bandwidth,reverb,gain,mp3,opus')
    p.add_argument('--prob', type=float, default=0.8)
    p.add_argument('--no-resume', action='store_true')
    p.add_argument('--transforms', default='clean,noise,mp3,opus,resample,bandwidth,reverb,gain')
    p.add_argument('--non-strict', action='store_true', help='Allow incomplete data (not for final benchmark)')
    return p.parse_args()


def get_asv(a):
    folder = Path(a.output) / 'manifests'
    if not all((folder / f'asv_{s}.csv').exists() for s in ('train','dev','eval')):
        print('Building ASV manifests...')
        root = unpack_if_needed(a.asv_root, Path(a.output) / 'extracted_asv')
        build_asvspoof_manifests(root, folder, strict=not a.non_strict)
    return {s: pd.read_csv(folder / f'asv_{s}.csv') for s in ('train','dev','eval')}


def experiment_path(a):
    return Path(a.output) / 'experiments' / a.experiment


def weights_path(a):
    return Path(a.model) if a.model else experiment_path(a) / 'best.pt'


def threshold_from_dev(a):
    file = experiment_path(a) / 'results' / 'asv_dev_metrics.json'
    if not file.exists():
        raise FileNotFoundError(f'Please run "eval --split dev" to calibrate threshold first: {file}')
    return float(json.loads(file.read_text())['eer_threshold'])


class ControlledDataset(AudioDataset):
    def __init__(self, df, transform, seed):
        super().__init__(df, train=False)
        self.transform = transform
        self.seed = seed

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = pad_crop(load_audio(row['path']), train=False)
        if self.transform != 'clean':
            rng = random.Random(f'{self.seed}|{self.transform}|{row.id}')
            x = apply(x, self.transform, rng)
        return torch.from_numpy(x.copy()), (0 if int(row.fake) else 1), str(row.id)


def run_controlled(a):
    asv = get_asv(a)
    calibration = threshold_from_dev(a)
    selection = subset_stratified(asv['eval'], a.max_eval or 2000, a.seed)
    net, _ = restore(weights_path(a), device_name())
    results = []
    out = experiment_path(a) / 'results' / 'controlled'
    out.mkdir(parents=True, exist_ok=True)
    for kind in a.transforms.split(','):
        kind = kind.strip()
        if kind != 'clean' and kind not in TRANSFORMS:
            raise ValueError(kind)
        print('Transformation:', kind, flush=True)
        ds = ControlledDataset(selection, kind, a.seed)
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                        pin_memory=torch.cuda.is_available())
        df = predict_scores(net, dl, device_name())
        df['transformation'] = kind
        df.to_csv(out / f'{kind}_scores.csv', index=False)
        m = score_summary(df.fake, df.score, threshold=calibration)
        m.update(model=a.experiment, transformation=kind,
                 subset=len(selection) != len(asv['eval']))
        results.append(m)
        print(f'  {kind}: EER={m["eer_pct"]:.3f}% n={m["n"]}', flush=True)
    pd.DataFrame(results).to_csv(out / 'controlled_comparison.csv', index=False)
    print('Saved:', out / 'controlled_comparison.csv')


def run_radar(a):
    root = unpack_if_needed(a.radar_root, Path(a.output) / 'extracted_radar')
    manifest = build_radar_manifest(root, Path(a.output) / 'manifests',
                                    split='eval', strict=not a.non_strict,
                                    language=a.radar_language.upper() or None)
    evaluate(weights_path(a), manifest, batch_size=a.batch_size, workers=a.workers,
             crops=a.crops, out_dir=experiment_path(a) / 'results',
             calibration=threshold_from_dev(a), limit=a.max_eval, seed=a.seed,
             name='radar_eval' + ('_' + a.radar_language.lower() if a.radar_language else ''))


def run_demo(a):
    if not a.audio:
        raise ValueError('Provide --audio path/to/file.wav or .flac')
    path = Path(a.audio)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.DataFrame([{'id': path.stem, 'path': str(path), 'fake': 0}])
    net, _ = restore(weights_path(a), device_name())
    scores = predict_scores(net, loader(df, 1, 0, crops=a.crops), device_name())
    score = float(scores.score.iloc[0])
    try:
        threshold = threshold_from_dev(a)
        prediction = 'SPOOF (AI/VC)' if score >= threshold else 'BONAFIDE'
    except FileNotFoundError:
        threshold, prediction = None, 'UNDECIDED — calibrate on ASV dev first'
    print(json.dumps({'file': str(path), 'spoof_logit_margin': score,
                      'dev_threshold': threshold, 'prediction': prediction}, indent=2))


def main():
    a = args_parser()
    if a.command == 'prepare':
        get_asv(a)
    elif a.command == 'train':
        if a.experiment == 'baseline':
            pass
        elif a.experiment.startswith('robust') or a.experiment.startswith('ablation'):
            pass
        else:
            raise ValueError('Use baseline, robust, or robust_* experiment names')
        train(get_asv(a), Path(a.output) / 'experiments', tag=a.experiment,
              epochs=a.epochs, batch_size=a.batch_size, workers=a.workers,
              max_train=a.max_train, dev_limit=a.max_dev, augment_kinds=a.augment,
              resume=not a.no_resume, seed=a.seed, lr=a.lr, aug_prob=a.prob,
              run_epochs=a.run_epochs)
    elif a.command == 'eval':
        manifest = get_asv(a)[a.split]
        calibration = None if a.split == 'dev' else threshold_from_dev(a)
        evaluate(weights_path(a), manifest, batch_size=a.batch_size, workers=a.workers,
                 crops=a.crops, out_dir=experiment_path(a) / 'results',
                 calibration=calibration, limit=a.max_eval, seed=a.seed,
                 name=f'asv_{a.split}')
    elif a.command == 'controlled':
        run_controlled(a)
    elif a.command == 'radar':
        run_radar(a)
    elif a.command == 'demo':
        run_demo(a)
    elif a.command == 'report':
        compare(Path(a.output) / 'experiments', Path(a.output) / 'report')
        files = {model: Path(a.output) / 'experiments' / model / 'results' / 'asv_eval_scores.csv'
                 for model in ('baseline','robust')}
        files = {k: v for k,v in files.items() if v.exists()}
        if files:
            roc_plot(files, Path(a.output) / 'report' / 'roc_asvspoof.png')


if __name__ == '__main__':
    main()
