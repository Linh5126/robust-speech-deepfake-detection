"""Waveform and log-Mel visualization, not input features of AASIST."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
from .inference_app import SR


def log_mel(x, n_mels=64):
    n_fft, hop=512,160
    x=np.pad(x,(0,max(0,n_fft-len(x))))
    f,t,z=stft(x,fs=SR,nperseg=n_fft,noverlap=n_fft-hop,nfft=n_fft,boundary='zeros',padded=True)
    mel=lambda hz: 2595*np.log10(1+hz/700)
    hz=lambda m: 700*(10**(m/2595)-1)
    edges=hz(np.linspace(mel(0),mel(SR/2),n_mels+2))
    a,b,c=edges[:-2,None],edges[1:-1,None],edges[2:,None]
    bank=np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b)))
    energy=bank@(np.abs(z)**2)
    return t,10*np.log10(np.maximum(energy,1e-12))


def plot_comparison(x,y):
    # Visualize at most the first 15 s; inference uses the first 64,600 samples.
    fig,ax=plt.subplots(2,2,figsize=(10,5),layout='constrained')
    mels=[log_mel(v[:15*SR]) for v in (x,y)]
    vmax=max(float(m.max()) for _,m in mels); vmin=vmax-80
    for i,(v,(t,m),title,color) in enumerate(zip((x,y),mels,('Audio gốc','Audio sau biến đổi'),('#346ba0','#ce8434'))):
        v=v[:15*SR]; step=max(1,len(v)//30000)
        ax[0,i].plot(np.arange(0,len(v),step)/SR,v[::step],lw=.65,color=color)
        ax[0,i].set(title=title,xlabel='Thời gian (s)',ylabel='Biên độ',ylim=(-max(1,float(np.max(np.abs(v)))),max(1,float(np.max(np.abs(v))))))
        ax[0,i].axvline(64600/SR,ls='--',color='#555555',lw=.8) if len(v)>=64600 else None
        im=ax[1,i].pcolormesh(t,np.arange(m.shape[0]),m,cmap='magma',vmin=vmin,vmax=vmax,shading='auto')
        ax[1,i].set(xlabel='Thời gian (s)',ylabel='Mel bin',title='Log-Mel (minh họa)')
    fig.colorbar(im,ax=ax[1,:],label='dB',shrink=.9)
    plt.close(fig)
    return fig
