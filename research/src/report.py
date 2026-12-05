"""Plots and comparison tables are generated from real score CSVs only."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
from .metrics import score_summary


def plot_history(folder):
    path = Path(folder) / 'history.csv'
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df.epoch, df.dev_subset_eer_pct, label='Development subset EER (%)')
    ax.set(xlabel='Epoch', ylabel='EER (%)', title=f'Learning curve: {path.parent.name}')
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(path.parent / 'learning_curve.png', dpi=150)
    plt.close(fig)


def compare(folder, out):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for p in sorted(folder.glob('*/results/*_metrics.json')):
        m = json.loads(p.read_text())
        row = dict(model=p.parents[1].name, **m)
        records.append(row)
    if not records:
        print('No results yet; first run eval for each model.'); return None
    df = pd.DataFrame(records)
    df.to_csv(out / 'comparison.csv', index=False)
    df = df[~df['subset'].fillna(False)]
    for dataset, sub in df.groupby('dataset'):
        if len(sub) == 0:
            continue
        fig, ax = plt.subplots(figsize=(max(5, len(sub)*1.3), 4))
        ax.bar(sub.model, sub.eer_pct)
        ax.set(ylabel='EER (%) — lower is better', title=f'{dataset}: full evaluation')
        ax.tick_params(axis='x', rotation=20)
        fig.tight_layout(); fig.savefig(out / f'eer_{dataset}.png', dpi=150)
        plt.close(fig)
    for model_dir in folder.iterdir():
        if model_dir.is_dir():
            plot_history(model_dir)
    lines = ['# Results — generated from actual predictions', '',
             'No numbers are fabricated. Subset results are marked explicitly.', '',
             df.to_string(index=False) if len(df) else 'Full evaluation is not available yet.', '']
    (out / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    return records


def roc_plot(score_files, output):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, file in score_files.items():
        df = pd.read_csv(file)
        if df.fake.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(df.fake, df.score)
        auc = roc_auc_score(df.fake, df.score)
        ax.plot(fpr, tpr, label=f'{name} AUC={auc:.3f}')
    ax.plot([0, 1], [0, 1], '--', alpha=.5)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Spoof detection ROC')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output, dpi=160); plt.close(fig)
