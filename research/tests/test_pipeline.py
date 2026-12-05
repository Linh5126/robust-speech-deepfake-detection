import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from src.aasist import Model, AASIST_CONFIG
from src.augmentation import apply
from src.datasets import build_asvspoof_manifests, build_radar_manifest, pad_crop, subset_stratified
from src.metrics import eer, score_summary


def fixture_asv(base):
    for part, abbr in [('train', 'T'), ('dev', 'D'), ('eval', 'E')]:
        audio_dir = base / f'ASVspoof2019_LA_{part}' / 'flac'
        audio_dir.mkdir(parents=True)
        protocol_dir = base / 'ASVspoof2019_LA_cm_protocols'
        protocol_dir.mkdir(parents=True, exist_ok=True)
        suf = 'trn' if part == 'train' else 'trl'
        with (protocol_dir / f'ASVspoof2019.LA.cm.{part}.{suf}.txt').open('w') as f:
            for n in range(4):
                uid = f'LA_{abbr}_{n:07d}'
                label = 'spoof' if n % 2 == 0 else 'bonafide'
                f.write(f'LA_0001 {uid} - A01 {label}\n')
                audio = np.sin(np.linspace(0, 200*np.pi, 8000, dtype=np.float32)) * 0.08
                sf.write(audio_dir / f'{uid}.flac', audio, 16000)


def test_shapes():
    torch.set_num_threads(2)
    model = Model(AASIST_CONFIG)
    assert sum(x.numel() for x in model.parameters()) == 297866
    with torch.no_grad():
        embeddings, logits = model(torch.randn(2, 64600))
    assert embeddings.shape == (2, 160)
    assert logits.shape == (2, 2)


def test_metrics():
    y = [1,1,0,0]
    s = [5.,3.,-1.,-2.]
    value, _ = eer(y, s)
    assert value < 1e-10
    assert score_summary(y, s)['auc'] == 1.


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        fixture_asv(base)
        m = build_asvspoof_manifests(base, base/'manifest')
        assert {k:len(v) for k,v in m.items()} == {'train':4,'dev':4,'eval':4}
        assert not (set(m['train'].id) & set(m['eval'].id))
        x = pad_crop(np.arange(10, dtype=np.float32))
        assert len(x) == 64600
        assert len(subset_stratified(m['dev'], 2)) == 2
        x = np.zeros(64600, dtype=np.float32)
        import random
        for kind in ('noise','gain','resample','bandwidth','reverb'):
            z = apply(x, kind, random.Random(0))
            assert z.shape == x.shape
            assert np.isfinite(z).all()


def test_radar():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        audio = base / 'RADAR2026-eval' / 'flac'
        audio.mkdir(parents=True)
        for idx, (language, label) in enumerate([('VI','spoof'),('EN','bonafide')]):
            uid = f'RADAR2026-EVAL{idx:06d}'
            sf.write(audio / f'{uid}.flac', np.zeros(2000), 16000)
            with (base/'label_RADAR2026-eval.txt').open('a') as f:
                f.write(f'{uid} 1.0 {label} 0.0-1.0-{label}\n')
            with (base/'lang_RADAR2026-eval.txt').open('a') as f:
                f.write(f'{uid} {language}\n')
        m = build_radar_manifest(base, base/'manifests')
        assert len(m) == 2
        assert m[m.language == 'VI'].fake.iloc[0] == 1
