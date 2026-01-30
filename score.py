# -*- coding: utf-8 -*-
"""
score.py
---------------------------------
多模态疲劳评估 - 评分逻辑模块

职责：
- 基于 reps 分割结果，提取每个 rep 的 EMG/IMU 特征
- 做规则评分（cheating / ecc control / ROM / tremor）
- 输出疲劳曲线（MNF 归一化）

只包含函数，不包含运行代码
"""

from __future__ import annotations
import numpy as np

from .features import (
    rms,
    extract_emg_rep_features,
    extract_imu_rep_features,
)


def _clamp_int(x, lo, hi):
    return int(max(lo, min(int(x), hi)))


def map_imu_idx_to_emg(s, p, e, fs_imu, fs_emg, emg_len):
    """
    把 IMU 的 (s,p,e) index 映射到 EMG index
    """
    sE = int(s * fs_emg / fs_imu)
    pE = int(p * fs_emg / fs_imu)
    eE = int(e * fs_emg / fs_imu)
    sE = _clamp_int(sE, 0, emg_len)
    pE = _clamp_int(pE, 0, emg_len)
    eE = _clamp_int(eE, 0, emg_len)
    return sE, pE, eE


def compute_scores(
    reps,
    w_norm,
    emg_signal,
    fs_imu=100,
    fs_emg=1000,
    # --- 评分阈值（你可后面统一写到 config）
    baseline_reps=5,
    score_start=100.0,
    # cheating detection
    start_win_sec=0.2,
    shock_percentile=90,      # 冲击阈值分位数
    emg_low_percentile=30,    # EMG 启动低阈值分位数
    cheat_penalty=15,
    # eccentric control
    ecc_fast_sec=0.8,
    ecc_penalty=10,
    # ROM
    rom_drop_ratio=0.85,
    rom_penalty=10,
    # tremor
    tremor_z=2.0,
    tremor_penalty=8,
    # rep 过滤
    min_rep_sec=0.3,
):
    """
    返回：
    - rep_scores: (n,) 每个 rep 评分 [0..100]
    - fatigue_curve: (n,) 以 MNF 为基础的 fatigue%（越低越疲劳）
    - features: dict（各 rep 特征）
    - flags: dict（各错误标记 0/1）
    - summary: dict（用于汇报）
    """

    w_norm = np.asarray(w_norm).reshape(-1)
    emg_signal = np.asarray(emg_signal).reshape(-1)

    # 1) rep 过滤（太短的不要）
    reps = [(s, p, e) for (s, p, e) in reps if (e - s) >= int(min_rep_sec * fs_imu)]
    n = len(reps)
    if n == 0:
        raise ValueError("No reps after filtering. Check segmentation or lower min_rep_sec.")

    # 2) 存每 rep 特征
    RMS_rep = np.zeros(n)
    iEMG_rep = np.zeros(n)
    MPF_rep = np.zeros(n)
    MNF_rep = np.zeros(n)
    RMS_ecc = np.zeros(n)

    ROMp = np.zeros(n)
    T_con = np.zeros(n)
    T_ecc = np.zeros(n)
    TempoRatio = np.zeros(n)
    TremorVar = np.zeros(n)

    for i, (s, p, e) in enumerate(reps):
        # --- IMU 特征
        imu_feat = extract_imu_rep_features(w_norm, s, p, e, fs_imu)
        ROMp[i] = imu_feat["ROMp"]
        T_con[i] = imu_feat["T_con"]
        T_ecc[i] = imu_feat["T_ecc"]
        TempoRatio[i] = imu_feat["TempoRatio"]
        TremorVar[i] = imu_feat["TremorVar"]

        # --- EMG 特征
        sE, pE, eE = map_imu_idx_to_emg(s, p, e, fs_imu, fs_emg, len(emg_signal))
        emg_feat = extract_emg_rep_features(emg_signal, sE, pE, eE, fs_emg)
        RMS_rep[i] = emg_feat["RMS"]
        iEMG_rep[i] = emg_feat["iEMG"]
        MPF_rep[i] = emg_feat["MPF"]
        MNF_rep[i] = emg_feat["MNF"]
        RMS_ecc[i] = emg_feat["RMS_ecc"]

    # 3) 疲劳曲线：MNF 相对 baseline（前几次 rep）
    baseN = min(baseline_reps, n)
    MNF_base = float(np.nanmean(MNF_rep[:baseN]))
    fatigue_curve = (MNF_rep / MNF_base) * 100.0  # 低于 100% 表示疲劳

    # 4) 评分逻辑（规则）
    rep_scores = np.full(n, score_start, dtype=float)

    cheat = np.zeros(n, dtype=int)
    ecc_bad = np.zeros(n, dtype=int)
    rom_bad = np.zeros(n, dtype=int)
    tremor = np.zeros(n, dtype=int)

    # --- baseline 统计（ROM、Tremor）
    ROM_base = float(np.nanmean(ROMp[:baseN]))
    trem_mean = float(np.nanmean(TremorVar[:baseN]))
    trem_std = float(np.nanstd(TremorVar[:baseN]))

    # --- cheating 阈值（冲击阈值 & EMG 启动阈值）
    win = int(start_win_sec * fs_imu)
    if baseN > 0:
        end_base_imu = reps[baseN - 1][2]
        end_base_emg = int(end_base_imu * fs_emg / fs_imu)
        shock_thr = float(np.percentile(np.abs(w_norm[:end_base_imu]), shock_percentile))
        emg_thr = float(np.percentile(np.abs(emg_signal[:max(10, min(len(emg_signal), end_base_emg))]), emg_low_percentile))
    else:
        shock_thr = float(np.percentile(np.abs(w_norm), shock_percentile))
        emg_thr = float(np.percentile(np.abs(emg_signal), emg_low_percentile))

    for i, (s, p, e) in enumerate(reps):
        # ---- A) cheating：开始瞬间冲击大，但 EMG 没启动
        w0 = max(0, s - win)
        w1 = min(len(w_norm), s + win)
        A_imp = float(np.max(np.abs(w_norm[w0:w1]))) if w1 > w0 else 0.0

        w0E = max(0, int((s - win) * fs_emg / fs_imu))
        w1E = min(len(emg_signal), int((s + win) * fs_emg / fs_imu))
        RMS_start = rms(emg_signal[w0E:w1E]) if w1E > w0E else 0.0

        if (A_imp > shock_thr) and (RMS_start < emg_thr * 1.2):
            cheat[i] = 1
            rep_scores[i] -= cheat_penalty

        # ---- B) 离心控制：下放太快
        if T_ecc[i] < ecc_fast_sec:
            ecc_bad[i] = 1
            rep_scores[i] -= ecc_penalty

        # ---- C) ROM：幅度下降（力竭/偷工减料）
        if ROMp[i] < rom_drop_ratio * ROM_base:
            rom_bad[i] = 1
            rep_scores[i] -= rom_penalty

        # ---- D) Tremor：抖动异常（高频震颤）
        if np.isfinite(TremorVar[i]) and np.isfinite(trem_mean) and np.isfinite(trem_std) and trem_std > 1e-9:
            if TremorVar[i] > (trem_mean + tremor_z * trem_std):
                tremor[i] = 1
                rep_scores[i] -= tremor_penalty

        rep_scores[i] = max(0.0, rep_scores[i])

    # 5) 汇总
    summary = {
        "n_reps": int(n),
        "mean_score": float(np.mean(rep_scores)),
        "min_score": float(np.min(rep_scores)),
        "MNF_base": float(MNF_base),
        "fatigue_min_pct": float(np.nanmin(fatigue_curve)),
        "cheat_count": int(np.sum(cheat)),
        "ecc_bad_count": int(np.sum(ecc_bad)),
        "rom_bad_count": int(np.sum(rom_bad)),
        "tremor_count": int(np.sum(tremor)),
    }

    features = {
        "RMS_rep": RMS_rep,
        "iEMG_rep": iEMG_rep,
        "MPF_rep": MPF_rep,
        "MNF_rep": MNF_rep,
        "RMS_ecc": RMS_ecc,
        "ROMp": ROMp,
        "T_con": T_con,
        "T_ecc": T_ecc,
        "TempoRatio": TempoRatio,
        "TremorVar": TremorVar,
    }

    flags = {
        "cheat": cheat,
        "ecc_bad": ecc_bad,
        "rom_bad": rom_bad,
        "tremor": tremor,
    }

    return rep_scores, fatigue_curve, features, flags, summary
