from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from src.inference_app import make_crops, CUT, SR
from src.model_registry import load_models
from src.service import analyze, export_csv
from src.transformations import CONDITIONS, apply_transform
from src.visualization import plot_comparison

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(2)
    weights = Path(__file__).resolve().parents[1] / 'checkpoints'
    if not all((weights / name).is_file() for name in ('baseline.pt', 'robust_v1.pt')):
        pytest.skip('Install the supplied checkpoint archive for checkpoint-dependent tests')
    return load_models('cpu', allow_partial=True)

@pytest.fixture
def audio():
    rng=np.random.default_rng(42)
    t=np.arange(2*SR)/SR
    return (.1*np.sin(2*np.pi*210*t)+.01*rng.normal(size=t.size)).astype('float32')

def test_checkpoint_provenance(models):
    m,r,missing=models
    assert {'baseline','robust'}.issubset(m)
    assert r[0]['Epoch']==11 and r[0]['Xác minh']=='Khớp benchmark'
    assert sum(p.numel() for p in m['baseline'].model.parameters())==297866

def test_crop(audio):
    assert make_crops(audio,1).shape==(1,CUT)
    assert np.array_equal(make_crops(audio,1)[0,:len(audio)],audio)

@pytest.mark.parametrize('condition',CONDITIONS)
def test_transform(audio,condition):
    if not shutil.which('ffmpeg') and ('MP3' in condition or 'Opus' in condition): pytest.skip('FFmpeg missing')
    y=apply_transform(audio,condition)
    assert y.shape==audio.shape and np.isfinite(y).all()
    if condition=='Gốc': assert np.array_equal(y,audio)
    else: assert not np.array_equal(y,audio)

def test_inference_csv_and_plots(tmp_path,audio,models):
    m,_,_=models
    path=tmp_path/'synthetic.wav';sf.write(path,audio,SR,subtype='FLOAT')
    x,y,df=analyze(path,'White noise 10 dB',m,'cpu')
    assert len(df)==len(m) and df['Score gốc'].notna().all()
    assert np.isfinite(df['Score sau']).all()
    csv=export_csv(df,'White noise 10 dB','cpu'); assert len(pd.read_csv(csv))==len(m)
    fig=plot_comparison(x,y); fig.savefig(tmp_path/'chart.png'); assert (tmp_path/'chart.png').stat().st_size>1000

def test_ui(models):
    from src.ui import build_ui
    m,r,missing=models
    app=build_ui(m,r,missing,'cpu',Path('samples'))
    assert app.blocks

def test_export_samples(tmp_path):
    from tools.export_demo_samples import export_samples
    root=tmp_path/'data';root.mkdir(); lines=[]
    for label in ('bonafide','spoof'):
        for i in range(3):
            uid=f'{label}{i}';lines.append(f's {uid} - - {label}');(root/f'{uid}.flac').write_bytes(b'dummy only for selection test')
    (root/'ASVspoof2019.LA.cm.eval.trl.txt').write_text('\n'.join(lines))
    z=export_samples(root,tmp_path/'samples.zip',2,1234)
    with zipfile.ZipFile(z) as f: assert len(f.namelist())==5
