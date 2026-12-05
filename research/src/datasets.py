"""Index ASVspoof 2019 LA and RADAR2026 with strict train/dev/eval separation."""
from __future__ import annotations
import os
import random
import tarfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
CUT = 64600


def _safe_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Archive path traversal blocked: ' + name)
    return path


def unpack_if_needed(root, target):
    """Only extract archives if no FLAC files exist. Can require many GB on Kaggle."""
    root, target = Path(root), Path(target)
    if next(root.rglob('*.flac'), None) is not None:
        return root
    archives = list(root.rglob('*.zip')) + list(root.rglob('*.tar.gz')) + list(root.rglob('*.tgz'))
    if not archives:
        raise FileNotFoundError(f'No FLAC or extractable ZIP/TAR found under {root}')
    target.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        print('Extracting', archive, '=>', target, flush=True)
        if archive.suffix.lower() == '.zip':
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    _safe_path(target, member.filename)
                z.extractall(target)
        else:
            with tarfile.open(archive, 'r:gz') as tar:
                members = tar.getmembers()
                for member in members:
                    _safe_path(target, member.name)
                    if member.issym() or member.islnk():
                        raise ValueError('Archive symlinks are not allowed')
                tar.extractall(target, members=members, filter='data')
    return target


def locate_protocol(root, split):
    candidates = sorted(Path(root).rglob('*.txt'))
    # ASVspoof native: ASVspoof2019.LA.cm.train.trn.txt, dev.trl.txt, eval.trl.txt.
    hits = [p for p in candidates if 'cm.' + split + '.' in p.name.lower()
            and ('LA' in p.name.upper())]
    if not hits:
        hits = [p for p in candidates if 'protocol' in str(p).lower() and split in p.name.lower()]
    if not hits:
        raise FileNotFoundError(f'Could not find ASVspoof LA {split} protocol in {root}')
    return hits[0]


def _index_flacs(root):
    flacs = list(Path(root).rglob('*.flac'))
    if not flacs:
        raise FileNotFoundError(f'No FLAC files in {root}')
    index = {p.stem: str(p) for p in flacs}
    print(f'Indexed {len(index):,} FLAC files under {root}', flush=True)
    return index


def build_asvspoof_manifests(root, out_dir, strict=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = _index_flacs(root)
    results = {}
    used_ids = set()
    for split in ('train', 'dev', 'eval'):
        rows, missing = [], []
        proto = locate_protocol(root, split)
        with open(proto, encoding='utf-8') as f:
            for line in f:
                tok = line.strip().split()
                if len(tok) < 5 or tok[-1].lower() not in ('spoof', 'bonafide'):
                    continue
                utt_id, label = tok[1], tok[-1].lower()
                if utt_id not in index:
                    missing.append(utt_id)
                    continue
                rows.append((utt_id, index[utt_id], int(label == 'spoof'), tok[-2], split))
        if strict and missing:
            raise FileNotFoundError(f'{split} protocol missing {len(missing)} FLAC files; first: {missing[:4]}')
        if not rows:
            raise ValueError(f'Empty ASVspoof split {split}: {proto}')
        df = pd.DataFrame(rows, columns=['id', 'path', 'fake', 'attack', 'split'])
        ids = set(df['id'])
        if len(ids) != len(df):
            raise ValueError(f'Duplicate utterance IDs in {split}')
        if ids.intersection(used_ids):
            raise ValueError('Train/dev/eval overlap detected')
        used_ids |= ids
        df.to_csv(out_dir / f'asv_{split}.csv', index=False)
        print(split, 'total=', len(df), 'real=', int((df.fake == 0).sum()),
              'fake=', int((df.fake == 1).sum()), 'missing=', len(missing), flush=True)
        results[split] = df
    return results


def build_radar_manifest(root, out_dir, split='eval', strict=True, language=None):
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = list(root.rglob(f'label_RADAR2026-{split}.txt'))
    langs = list(root.rglob(f'lang_RADAR2026-{split}.txt'))
    if not matches or not langs:
        raise FileNotFoundError(f'Need label_RADAR2026-{split}.txt and lang_RADAR2026-{split}.txt')
    index = _index_flacs(root)
    lang_map = {}
    for line in langs[0].read_text(encoding='utf-8').splitlines():
        tok = line.split()
        if len(tok) >= 2:
            lang_map[tok[0]] = tok[1].upper()
    rows, missing = [], []
    for line in matches[0].read_text(encoding='utf-8').splitlines():
        tok = line.split()
        if len(tok) < 3 or tok[2] not in ('bonafide', 'spoof'):
            continue
        uid, fake = tok[0], int(tok[2] == 'spoof')
        if language and lang_map.get(uid, 'UNK') != language.upper():
            continue
        if uid not in index:
            missing.append(uid)
            continue
        rows.append((uid, index[uid], fake, lang_map.get(uid, 'UNK'), split))
    if strict and missing:
        raise FileNotFoundError(f'RADAR {split} audio missing for {len(missing)} IDs, e.g. {missing[:4]}')
    if not rows:
        raise ValueError('No labeled RADAR rows found')
    df = pd.DataFrame(rows, columns=['id', 'path', 'fake', 'language', 'split'])
    if df.id.duplicated().any():
        raise ValueError('RADAR IDs duplicated')
    filename = f'radar_{split}' + ('_' + language.lower() if language else '') + '.csv'
    df.to_csv(out_dir / filename, index=False)
    print('RADAR', split, 'total=', len(df), 'languages=', df.language.value_counts().to_dict(), flush=True)
    return df


def subset_stratified(df, limit, seed=1234):
    if not limit or limit >= len(df):
        return df.reset_index(drop=True)
    if limit < 2:
        raise ValueError('Stratified subset needs at least 2 files')
    weights = df['fake'].value_counts(normalize=True)
    counts = {cl: max(1, int(round(limit * weights[cl]))) for cl in weights.index}
    while sum(counts.values()) > limit:
        key = max(counts, key=lambda k: counts[k]); counts[key] -= 1
    while sum(counts.values()) < limit:
        key = min(counts, key=lambda k: counts[k]); counts[key] += 1
    parts = [sub.sample(n=min(len(sub), counts[label]), random_state=seed)
             for label, sub in df.groupby('fake')]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def pad_crop(x, train=False, cut=CUT):
    if x.size == 0:
        raise ValueError('Audio is empty')
    if len(x) >= cut:
        start = random.randrange(len(x) - cut + 1) if train else 0
        return x[start:start + cut]
    return np.resize(x, cut).astype('float32')


def load_audio(path):
    audio, sr = sf.read(path, dtype='float32', always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd
        g = gcd(int(sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype('float32')
    if len(audio) == 0:
        raise ValueError(f'Empty audio: {path}')
    return np.nan_to_num(audio).astype('float32')


class AudioDataset(Dataset):
    def __init__(self, manifest, train=False, augment=None, crops=1):
        self.df = manifest.reset_index(drop=True)
        self.train = train
        self.augment = augment
        self.crops = max(1, crops)
        if train and self.crops != 1:
            raise ValueError('Multiple inference crops only, not train')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = load_audio(row['path'])
        if self.crops == 1:
            x = pad_crop(audio, train=self.train)
            if self.augment is not None:
                x = self.augment(x)
            tensor = torch.from_numpy(np.ascontiguousarray(x))
        else:
            if len(audio) >= CUT:
                starts = np.linspace(0, len(audio) - CUT, self.crops, dtype=int)
                pieces = [audio[s:s+CUT] for s in starts]
            else:
                pieces = [pad_crop(audio) for _ in range(self.crops)]
            tensor = torch.from_numpy(np.stack(pieces).astype('float32'))
        # Original AASIST labels: 0 spoof, 1 bonafide.
        y = 0 if int(row.fake) == 1 else 1
        return tensor, y, str(row.id)
