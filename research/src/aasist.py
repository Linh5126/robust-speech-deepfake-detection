"""AASIST architecture, adapted from NAVER clovaai/aasist/models/AASIST.py.
Original code Copyright (c) 2021-present NAVER Corp. (MIT).
Reference: https://github.com/clovaai/aasist
The layer topology, parameters and raw-waveform interface follow AASIST.
"""
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_normal_(self.att_weight)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x):
        x = self.input_drop(x)
        pair = x.unsqueeze(2) * x.unsqueeze(1)
        att = torch.tanh(self.att_proj(pair)) @ self.att_weight
        att = F.softmax(att / self.temp, dim=-2).squeeze(-1)
        h = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        b, n, c = h.shape
        return self.act(self.bn(h.reshape(-1, c)).reshape(b, n, c))


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.empty(out_dim, 1))
        for p in (self.att_weight11, self.att_weight22, self.att_weight12, self.att_weightM):
            nn.init.xavier_normal_(p)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = x.mean(dim=1, keepdim=True)
        x = self.input_drop(x)
        a = torch.tanh(self.att_proj(x.unsqueeze(2) * x.unsqueeze(1)))
        board = torch.zeros_like(a[..., :1])
        board[:, :n1, :n1] = a[:, :n1, :n1] @ self.att_weight11
        board[:, n1:, n1:] = a[:, n1:, n1:] @ self.att_weight22
        board[:, :n1, n1:] = a[:, :n1, n1:] @ self.att_weight12
        board[:, n1:, :n1] = a[:, n1:, :n1] @ self.att_weight12
        att = F.softmax(board / self.temp, dim=-2).squeeze(-1)
        master_att = torch.tanh(self.att_projM(x * master)) @ self.att_weightM
        master_att = F.softmax(master_att / self.temp, dim=-2).squeeze(-1)
        master = self.proj_with_attM(torch.matmul(master_att.unsqueeze(1), x)) + self.proj_without_attM(master)
        h = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        b, n, c = h.shape
        h = self.act(self.bn(h.reshape(-1, c)).reshape(b, n, c))
        return h[:, :n1], h[:, n1:], master


class GraphPool(nn.Module):
    def __init__(self, k, in_dim, p):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = self.sigmoid(self.proj(self.drop(h)))
        n = max(int(h.size(1) * self.k), 1)
        idx = torch.topk(scores, n, dim=1).indices.expand(-1, -1, h.size(2))
        return torch.gather(h * scores, 1, idx)


class CONV(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1,
                 stride=1, padding=0, dilation=1, bias=False, groups=1, mask=False):
        super().__init__()
        if in_channels != 1 or bias or groups != 1:
            raise ValueError('Sinc-style fixed filters require 1 input channel, no bias/groups.')
        self.out_channels = out_channels
        self.kernel_size = kernel_size + (kernel_size % 2 == 0)
        self.stride, self.padding, self.dilation = stride, padding, dilation
        fft = 512
        f = (sample_rate // 2) * np.linspace(0, 1, fft // 2 + 1)
        mel = self.to_mel(f)
        bands = self.to_hz(np.linspace(mel.min(), mel.max(), out_channels + 1))
        support = np.arange(-(self.kernel_size - 1) / 2, (self.kernel_size - 1) / 2 + 1)
        bp = np.zeros((out_channels, self.kernel_size), dtype=np.float32)
        for i in range(out_channels):
            fmin, fmax = bands[i:i + 2]
            high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * support / sample_rate)
            low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * support / sample_rate)
            bp[i] = np.hamming(self.kernel_size) * (high - low)
        # Original implementation stores fixed filters as non-parameter, non-buffer.
        self.band_pass = torch.tensor(bp)

    def forward(self, x, mask=False):
        filt = self.band_pass.clone().to(x.device)
        if mask:
            length = random.randint(0, min(19, self.out_channels - 1))
            if length:
                start = random.randint(0, self.out_channels - length)
                filt[start:start + length] = 0
        return F.conv1d(x, filt.view(self.out_channels, 1, self.kernel_size),
                        stride=self.stride, padding=self.padding, dilation=self.dilation)


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], (2, 3), padding=(1, 1))
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], (2, 3), padding=(0, 1))
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], (1, 3), padding=(0, 1))
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        identity = x
        # Original AASIST uses x here even when the non-first BN is defined.
        out = self.conv1(x)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        out += identity
        return self.mp(out)


AASIST_CONFIG = {
    'nb_samp': 64600,
    'first_conv': 128,
    'filts': [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    'gat_dims': [64, 32],
    'pool_ratios': [0.5, 0.7, 0.5, 0.5],
    'temperatures': [2.0, 2.0, 100.0, 100.0],
}


class Model(nn.Module):
    def __init__(self, d_args=None):
        super().__init__()
        args = d_args or AASIST_CONFIG
        f = args['filts']
        g = args['gat_dims']
        p = args['pool_ratios']
        t = args['temperatures']
        self.conv_time = CONV(f[0], args['first_conv'])
        self.first_bn = nn.BatchNorm2d(1)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(*[
            nn.Sequential(Residual_block(f[1], first=True)),
            nn.Sequential(Residual_block(f[2])),
            nn.Sequential(Residual_block(f[3])),
            nn.Sequential(Residual_block(f[4])),
            nn.Sequential(Residual_block(f[4])),
            nn.Sequential(Residual_block(f[4])),
        ])
        self.pos_S = nn.Parameter(torch.randn(1, 23, f[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, g[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, g[0]))
        self.GAT_layer_S = GraphAttentionLayer(f[-1][-1], g[0], temperature=t[0])
        self.GAT_layer_T = GraphAttentionLayer(f[-1][-1], g[0], temperature=t[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(g[0], g[1], temperature=t[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(g[1], g[1], temperature=t[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(g[0], g[1], temperature=t[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(g[1], g[1], temperature=t[2])
        self.pool_S = GraphPool(p[0], g[0], 0.3)
        self.pool_T = GraphPool(p[1], g[0], 0.3)
        self.pool_hS1 = GraphPool(p[2], g[1], 0.3)
        self.pool_hT1 = GraphPool(p[2], g[1], 0.3)
        self.pool_hS2 = GraphPool(p[2], g[1], 0.3)
        self.pool_hT2 = GraphPool(p[2], g[1], 0.3)
        self.out_layer = nn.Linear(5 * g[1], 2)

    def forward(self, x, Freq_aug=False):
        x = self.conv_time(x.unsqueeze(1), mask=Freq_aug).unsqueeze(1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.selu(self.first_bn(x))
        e = self.encoder(x)
        eS = torch.max(torch.abs(e), dim=3).values.transpose(1, 2) + self.pos_S
        eT = torch.max(torch.abs(e), dim=2).values.transpose(1, 2)
        outS = self.pool_S(self.GAT_layer_S(eS))
        outT = self.pool_T(self.GAT_layer_T(eT))
        t1, s1, m1 = self.HtrgGAT_layer_ST11(outT, outS, master=self.master1)
        s1, t1 = self.pool_hS1(s1), self.pool_hT1(t1)
        ta, sa, ma = self.HtrgGAT_layer_ST12(t1, s1, master=m1)
        t1, s1, m1 = t1 + ta, s1 + sa, m1 + ma
        t2, s2, m2 = self.HtrgGAT_layer_ST21(outT, outS, master=self.master2)
        s2, t2 = self.pool_hS2(s2), self.pool_hT2(t2)
        ta, sa, ma = self.HtrgGAT_layer_ST22(t2, s2, master=m2)
        t2, s2, m2 = t2 + ta, s2 + sa, m2 + ma
        t1, t2 = self.drop_way(t1), self.drop_way(t2)
        s1, s2 = self.drop_way(s1), self.drop_way(s2)
        m1, m2 = self.drop_way(m1), self.drop_way(m2)
        outT = torch.max(t1, t2)
        outS = torch.max(s1, s2)
        master = torch.max(m1, m2)
        hidden = torch.cat([
            torch.max(torch.abs(outT), dim=1).values, outT.mean(dim=1),
            torch.max(torch.abs(outS), dim=1).values, outS.mean(dim=1),
            master.squeeze(1)
        ], dim=1)
        hidden = self.drop(hidden)
        return hidden, self.out_layer(hidden)
