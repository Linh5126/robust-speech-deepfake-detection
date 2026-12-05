"""Audio transformations for demonstration; not a claim of platform emulation."""
import shutil
import subprocess
import numpy as np
from scipy.signal import butter, sosfilt, resample_poly
from .inference_app import SR, add_white_noise, add_synthetic_reverb, mp3_roundtrip

CONDITIONS = ['Gốc', 'White noise 20 dB', 'White noise 10 dB', 'White noise 5 dB',
              'White noise 0 dB', 'Reverb RT60=0.3 s', 'Reverb RT60=0.6 s',
              'Reverb RT60=1.0 s', 'MP3 32 kbps', 'Opus 16 kbps', 'Opus 32 kbps',
              'Resample 8 kHz', 'Low-pass 3 kHz', 'Gain -6 dB',
              'Noise 10 dB + MP3 32 kbps', 'Noise 5 dB + Reverb 0.3 s']


def opus_roundtrip(x, kbps):
    if not shutil.which('ffmpeg'):
        raise RuntimeError('Cần FFmpeg trong PATH để chạy Opus.')
    base = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-threads', '1']
    enc = subprocess.run(base+['-f','f32le','-ac','1','-ar',str(SR),'-i','pipe:0',
                               '-c:a','libopus','-b:a',f'{kbps}k','-f','ogg','pipe:1'],
                         input=x.astype('<f4').tobytes(),capture_output=True,timeout=60)
    if enc.returncode:
        raise RuntimeError('Opus encode: '+enc.stderr.decode(errors='replace')[:200])
    dec = subprocess.run(base+['-i','pipe:0','-ac','1','-ar',str(SR),'-f','f32le','pipe:1'],
                         input=enc.stdout,capture_output=True,timeout=60)
    if dec.returncode:
        raise RuntimeError('Opus decode: '+dec.stderr.decode(errors='replace')[:200])
    y = np.frombuffer(dec.stdout,dtype='<f4').copy()
    if not y.size:
        raise ValueError('Opus decoder returned empty audio.')
    return np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)].clip(-1,1).astype('float32')


def apply_transform(x, condition, seed=1234):
    if condition not in CONDITIONS:
        raise ValueError('Điều kiện không hợp lệ.')
    if condition=='Gốc': y=x.copy()
    elif condition.startswith('White noise '): y=add_white_noise(x,float(condition.split()[2]),seed)
    elif condition.startswith('Reverb RT60='): y=add_synthetic_reverb(x,float(condition.split('=')[1].split()[0]),seed)
    elif condition=='MP3 32 kbps': y=mp3_roundtrip(x,32)
    elif condition.startswith('Opus '): y=opus_roundtrip(x,int(condition.split()[1]))
    elif condition=='Resample 8 kHz': y=resample_poly(resample_poly(x,1,2),2,1)[:len(x)]
    elif condition=='Low-pass 3 kHz': y=sosfilt(butter(6,3000,fs=SR,output='sos'),x)
    elif condition=='Gain -6 dB': y=x*10**(-6/20)
    elif condition=='Noise 10 dB + MP3 32 kbps': y=mp3_roundtrip(add_white_noise(x,10,seed),32)
    else: y=add_synthetic_reverb(add_white_noise(x,5,seed),.3,seed+1)
    y=np.asarray(y,dtype=np.float32)
    if y.shape!=x.shape or not np.isfinite(y).all():
        raise ValueError('Audio biến đổi sai kích thước hoặc có NaN/Inf.')
    return y
