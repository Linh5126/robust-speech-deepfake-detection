"""Label-preserving waveform transformations, sampled only from the train set.
Codec transcoding requires the ffmpeg executable. It is never silently simulated.
"""
from __future__ import annotations
import math
import random
import shutil
import subprocess
import numpy as np
from scipy import signal

SR = 16000


def _clean(x):
    return np.nan_to_num(np.clip(x, -1, 1)).astype('float32')


def add_noise(x, rng, snr_db=None):
    snr = rng.uniform(5, 30) if snr_db is None else snr_db
    noise = np.random.default_rng(rng.getrandbits(32)).standard_normal(len(x)).astype('float32')
    factor = np.sqrt((np.mean(x*x) + 1e-9) / (np.mean(noise*noise) + 1e-9) / (10**(snr/10)))
    return _clean(x + factor * noise)


def resample_loss(x, rng):
    target = rng.choice((4000, 6000, 8000, 12000))
    x_low = signal.resample_poly(x, target, SR)
    return _clean(signal.resample_poly(x_low, SR, target)[:len(x)])


def bandwidth(x, rng):
    cutoff = rng.uniform(2300, 6900)
    sos = signal.butter(5, cutoff, btype='low', fs=SR, output='sos')
    return _clean(signal.sosfilt(sos, x))


def reverb(x, rng):
    duration = rng.uniform(.06, .22)
    count = max(4, int(duration * SR))
    t = np.arange(count) / SR
    rir = np.random.default_rng(rng.getrandbits(32)).standard_normal(count).astype('float32') * np.exp(-t * rng.uniform(15, 45))
    rir[0] += 4.0
    rir /= np.sqrt(np.sum(rir*rir) + 1e-8)
    out = signal.fftconvolve(x, rir, mode='full')[:len(x)]
    return _clean(out)


def gain(x, rng):
    db = rng.uniform(-12, 6)
    return _clean(x * (10 ** (db / 20)))


def codec(x, rng, kind='mp3'):
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg is needed for real MP3/Opus codec augmentation.')
    if kind == 'mp3':
        enc = ['-c:a', 'libmp3lame', '-b:a', rng.choice(['24k', '32k', '48k']), '-f', 'mp3']
    elif kind == 'opus':
        enc = ['-c:a', 'libopus', '-b:a', rng.choice(['12k', '20k', '32k']), '-f', 'ogg']
    else:
        raise ValueError(kind)
    raw = _clean(x).tobytes()
    a = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                        '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0',
                        *enc, 'pipe:1'], input=raw, capture_output=True, timeout=15)
    if a.returncode:
        raise RuntimeError(f'ffmpeg encoding {kind} failed: {a.stderr.decode(errors="replace")[:250]}')
    b = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                        '-i', 'pipe:0', '-f', 'f32le', '-ar', str(SR), '-ac', '1', 'pipe:1'],
                       input=a.stdout, capture_output=True, timeout=15)
    if b.returncode:
        raise RuntimeError(f'ffmpeg decoding {kind} failed: {b.stderr.decode(errors="replace")[:250]}')
    z = np.frombuffer(b.stdout, dtype='<f4').copy()
    if len(z) < len(x):
        z = np.pad(z, (0, len(x)-len(z)))
    return _clean(z[:len(x)])


TRANSFORMS = {
    'noise': add_noise,
    'resample': resample_loss,
    'bandwidth': bandwidth,
    'reverb': reverb,
    'gain': gain,
    'mp3': lambda x, rng: codec(x, rng, 'mp3'),
    'opus': lambda x, rng: codec(x, rng, 'opus'),
}


def apply(x, kind, rng=None):
    rng = rng or random.Random()
    if kind not in TRANSFORMS:
        raise ValueError(f'Unknown augmentation: {kind}')
    return TRANSFORMS[kind](x, rng)


class RobustAugment:
    """A single random transform with p=.8, occasional 2nd, preserving labels."""
    def __init__(self, kinds, prob=0.8):
        self.kinds = [x.strip() for x in kinds.split(',') if x.strip()] if isinstance(kinds, str) else list(kinds)
        self.prob = prob
        unknown = set(self.kinds).difference(TRANSFORMS)
        if unknown:
            raise ValueError(f'Unknown transformations: {unknown}')
        if any(k in self.kinds for k in ('mp3', 'opus')) and not shutil.which('ffmpeg'):
            raise RuntimeError('ffmpeg is missing; remove mp3/opus or install ffmpeg on Kaggle.')

    def __call__(self, x):
        rng = random
        if self.kinds and rng.random() < self.prob:
            kind = rng.choice(self.kinds)
            x = apply(x, kind, rng)
            if rng.random() < 0.15:
                kind2 = rng.choice(self.kinds)
                x = apply(x, kind2, rng)
        return x
