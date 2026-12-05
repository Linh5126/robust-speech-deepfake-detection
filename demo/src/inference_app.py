"""Shared, testable inference for CS431 AASIST (checkpoint required).
Convention: score = logits[spoof=0] - logits[bonafide=1], larger -> fake.
Do not interpret sigmoid(score) as calibrated probability.
"""
from __future__ import annotations
import hashlib
import io
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly
from .aasist import Model, AASIST_CONFIG

SR = 16000
CUT = 64600


def audio_hash(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20), b''): h.update(chunk)
    return h.hexdigest()


def read_audio(path):
    """Decode user media to mono PCM 16 kHz; works with MP3/Opus via FFmpeg.

    Only accept files supplied by user; no remote URL execution.
    """
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(str(p))
    if p.stat().st_size > 100*1024*1024: raise ValueError('File exceeds 100 MiB limit')
    # Match training/evaluation decoder for supported PCM/FLAC files.
    try:
        info=sf.info(str(p))
        if info.duration>300: raise ValueError('Audio exceeds 300 seconds')
        x,sr=sf.read(str(p),dtype='float32',always_2d=False)
        if x.ndim>1: x=x.mean(axis=1)
        if sr!=SR:
            from math import gcd
            g=gcd(int(sr),SR); x=resample_poly(x,SR//g,int(sr)//g)
    except (RuntimeError, OSError):
        if not shutil.which('ffmpeg'): raise RuntimeError('Need FFmpeg to decode this audio format')
        proc=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-i',str(p),
                             '-vn','-t','301','-f','f32le','-ac','1','-ar','16000','pipe:1'],
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        if proc.returncode: raise ValueError('Failed to decode audio: '+proc.stderr.decode(errors='replace')[:200])
        x=np.frombuffer(proc.stdout,dtype='<f4').copy()
    if len(x)>300*SR: raise ValueError('Audio exceeds 300 seconds')
    if x.size < 256: raise ValueError('Audio too short (<16 ms)')
    if not np.isfinite(x).all(): raise ValueError('Audio contains NaN/Inf')
    return x.astype(np.float32)


def make_crops(x, count=1):
    if count not in (1,3): raise ValueError('crops must be 1 or 3')
    if len(x) < CUT: return np.stack([np.resize(x,CUT)]*count).astype('float32')
    start=np.linspace(0,len(x)-CUT,count,dtype=np.int64)
    return np.stack([x[s:s+CUT] for s in start]).astype('float32')


def add_white_noise(x,snr_db=10,seed=1234):
    rng=np.random.default_rng(seed)
    n=rng.standard_normal(len(x)).astype('float32')
    n-=n.mean()
    scale=np.sqrt(np.mean(x.astype('float64')**2)+1e-12)/(
        np.sqrt(np.mean(n.astype('float64')**2)+1e-12)*10**(snr_db/20))
    return np.clip(x+scale*n,-1,1).astype('float32')


def add_synthetic_reverb(x,rt60=.6,seed=1234):
    rng=np.random.default_rng(seed)
    n=max(16,int(SR*1.3*rt60))
    t=np.arange(n,dtype=np.float64)/SR
    ir=(rng.standard_normal(n)*np.exp(np.log(1e-3)*t/rt60)).astype('float32')
    ir[0]+=max(1.0,0.2*np.sqrt(n))
    ir/=np.sqrt(np.sum(ir.astype('float64')**2)+1e-12)
    return np.clip(fftconvolve(x,ir,mode='full')[:len(x)],-1,1).astype('float32')


def mp3_roundtrip(x,kbps=32):
    if not shutil.which('ffmpeg'): raise RuntimeError('FFmpeg required for MP3 transformation')
    base=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1']
    enc=subprocess.run(base+['-f','f32le','-ac','1','-ar',str(SR),'-i','pipe:0',
                             '-codec:a','libmp3lame','-b:a',f'{kbps}k','-f','mp3','pipe:1'],
                       input=x.astype('<f4').tobytes(),capture_output=True,timeout=60)
    if enc.returncode: raise RuntimeError('MP3 encoding failed: '+enc.stderr.decode(errors='replace')[:160])
    dec=subprocess.run(base+['-i','pipe:0','-ac','1','-ar',str(SR),'-f','f32le','pipe:1'],
                       input=enc.stdout,capture_output=True,timeout=60)
    if dec.returncode: raise RuntimeError('MP3 decoding failed: '+dec.stderr.decode(errors='replace')[:160])
    y=np.frombuffer(dec.stdout,dtype='<f4').copy()
    return np.clip(np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)],-1,1).astype('float32')


def transform(x,condition,seed=1234):
    if condition=='Gốc': return x.copy()
    if condition=='White noise 10 dB': return add_white_noise(x,10,seed)
    if condition=='White noise 0 dB': return add_white_noise(x,0,seed)
    if condition=='Reverb RT60=0.6 s': return add_synthetic_reverb(x,.6,seed)
    if condition=='MP3 32 kbps': return mp3_roundtrip(x,32)
    if condition=='Noise 10 dB + MP3 32 kbps': return mp3_roundtrip(add_white_noise(x,10,seed),32)
    raise ValueError('Unknown condition: '+str(condition))


@dataclass
class LoadedModel:
    name: str
    path: str
    model: torch.nn.Module
    threshold: float | None
    sha256: str


def load_checkpoint(name,path,device='cpu',threshold=None):
    """Load ONLY checkpoints created by your own training; restricted weights-only loading is used."""
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(str(p))
    ck=torch.load(str(p),map_location='cpu',weights_only=True)
    if not isinstance(ck,dict) or 'model' not in ck: raise ValueError(f'Not an AASIST training checkpoint: {p}')
    model=Model(AASIST_CONFIG)
    model.load_state_dict(ck['model'],strict=True)
    for param in model.parameters():
        if not torch.isfinite(param).all(): raise FloatingPointError(f'Nonfinite parameter in {p}')
    model.to(device).float().eval()
    return LoadedModel(name,str(p),model,threshold,audio_hash(p))


@torch.inference_mode()
def score_audio(loaded,x,crops=1,device='cpu'):
    xt=torch.from_numpy(make_crops(x,crops)).to(device)
    _,logits=loaded.model(xt)
    if not torch.isfinite(logits).all(): raise FloatingPointError(f'Nonfinite logits from {loaded.name}')
    z=logits.mean(dim=0)
    score=float((z[0]-z[1]).item())
    if loaded.threshold is None: pred='Chưa hiệu chỉnh ngưỡng'
    else: pred='Giả (Spoof)' if score>=loaded.threshold else 'Thật (Bonafide)'
    return {'model':loaded.name,'score':score,'threshold':loaded.threshold,
            'decision':pred,'checkpoint_sha256':loaded.sha256}


def load_model_config(path):
    """JSON: {\"models\": {\"baseline\": {\"checkpoint\":...,\"threshold\":...}}}"""
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data.get('models'),dict): raise ValueError('model config must contain object "models"')
    return data
