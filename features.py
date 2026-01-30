# -*- coding: utf-8 -*-
"""
features.py
---------------------------------
多模态疲劳评估 - 特征工程模块

包含：
- EMG: RMS, iEMG, MPF, MNF
- IMU: ROM, Tempo, Tremor
- Rep 级统一接口

"""
from __future__ import annotations
import numpy as np
from scipy.signal import welch


# ======================
# 工具函数
# ======================

def _to_1d(x):
    """转为一维 numpy array，自动剔除 NaN"""
    arr = np.asarray(x).reshape(-1)
    return arr[np.isfinite(arr)]


def safe_nperseg(n, prefer=256, min_n=32):
    """Welch 自动安全 nperseg"""
    if n <= 0:
        return 0
    return int(max(min(prefer, n), min_n))


# ======================
# EMG 时域特征
# ======================

def rms(x):
    """均方根 RMS"""
    x = _to_1d(x)
    if len(x) == 0:
        return np.nan
    return np.sqrt(np.mean(x ** 2))


def iemg(x):
    """积分肌电 iEMG"""
    x = _to_1d(x)
    if len(x) == 0:
        return np.nan
    return np.sum(np.abs(x))


# ======================
# EMG 频域特征（疲劳）
# ======================

def psd_welch(x, fs):
    x = _to_1d(x)
    if len(x) < 32:
        return None, None
    nperseg = safe_nperseg(len(x))
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    return f, Pxx


def mean_power_frequency(x, fs):
    """MPF 平均功率频率"""
    f, Pxx = psd_welch(x, fs)
    if f is None:
        return np.nan
    return np.sum(f * Pxx) / np.sum(Pxx)


def median_frequency(x, fs):
    """MNF 中值频率（肌肉疲劳金标准）"""
    f, Pxx = psd_welch(x, fs)
    if f is None:
        return np.nan
    cdf = np.cumsum(Pxx)
    return f[np.searchsorted(cdf, np.sum(Pxx) / 2)]


# ======================
# IMU 姿态特征
# ======================

def gyro_magnitude(wx, wy, wz):
    """角速度模长"""
    wx = _to_1d(wx)
    wy = _to_1d(wy)
    wz = _to_1d(wz)
    n = min(len(wx), len(wy), len(wz))
    return np.sqrt(wx[:n]**2 + wy[:n]**2 + wz[:n]**2)


def rom_proxy_from_gyro(w_norm, fs):
    """角度幅值代理 ROM ≈ ∫|w| dt"""
    w = _to_1d(w_norm)
    if len(w) == 0:
        return np.nan
    return np.sum(w) / fs


def tempo_features(s, p, e, fs):
    """节奏特征"""
    T_con = (p - s) / fs
    T_ecc = (e - p) / fs
    ratio = T_ecc / T_con if T_con > 1e-6 else np.nan
    return T_con, T_ecc, ratio


def tremor_highfreq_var(sig):
    """高频抖动方差"""
    x = _to_1d(sig)
    if len(x) < 3:
        return np.nan
    return np.var(np.diff(x))


# ======================
# Rep 级统一接口
# ======================

def extract_emg_rep_features(emg, s, p, e, fs):
    """
    单 rep EMG 特征
    """
    emg = _to_1d(emg)
    seg = emg[s:e]
    seg_ecc = emg[p:e]

    return {
        "RMS": rms(seg),
        "iEMG": iemg(seg),
        "MPF": mean_power_frequency(seg, fs),
        "MNF": median_frequency(seg, fs),
        "RMS_ecc": rms(seg_ecc)
    }


def extract_imu_rep_features(w_norm, s, p, e, fs):
    """
    单 rep IMU 特征
    """
    seg = w_norm[s:e]

    ROMp = rom_proxy_from_gyro(seg, fs)
    T_con, T_ecc, ratio = tempo_features(s, p, e, fs)
    tremor = tremor_highfreq_var(seg)

    return {
        "ROMp": ROMp,
        "T_con": T_con,
        "T_ecc": T_ecc,
        "TempoRatio": ratio,
        "TremorVar": tremor
    }
