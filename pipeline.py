# -*- coding: utf-8 -*-

from __future__ import annotations
import os
import numpy as np
import pandas as pd

from .segment import segment_reps_by_gyro
from .score import compute_scores
from .report import build_error_flags_from_flags, generate_training_report


def _read_first_col_as_1d(csv_path: str) -> np.ndarray:
    """读csv第一列为信号（用于 EMG 只有一列的情况）"""
    df = pd.read_csv(csv_path)
    x = df.iloc[:, 0].to_numpy()
    return np.asarray(x).reshape(-1)


def _read_3cols_xyz(csv_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读csv前三列为 x,y,z（适用于 acc/gyr）"""
    df = pd.read_csv(csv_path)
    x = df.iloc[:, 0].to_numpy()
    y = df.iloc[:, 1].to_numpy()
    z = df.iloc[:, 2].to_numpy()
    return np.asarray(x).reshape(-1), np.asarray(y).reshape(-1), np.asarray(z).reshape(-1)


def _norm3(x, y, z) -> np.ndarray:
    n = min(len(x), len(y), len(z))
    if n <= 0:
        return np.array([])
    x = x[:n]; y = y[:n]; z = z[:n]
    return np.sqrt(x*x + y*y + z*z)


def run_session(
    gyr_csv_path: str,
    emg_csv_path: str,
    acc_csv_path: str | None = None,
    fs_imu: float = 100,
    fs_emg: float = 1000,
    # 分割参数
    seg_thr: float | None = None,
    seg_min_gap_sec: float = 0.3,
    seg_min_len_sec: float = 0.3,
    # 评分参数（会传给 compute_scores）
    **score_kwargs
):
    """
    跑一个 session（一个 project / 一个受试者的一次实验）

    返回：
    - out: dict 包含 rep_scores, fatigue_curve, features, flags, summary, reps, thr
    - report_text: str 报告
    """

    # 1) 读取 gyro -> w_norm
    gx, gy, gz = _read_3cols_xyz(gyr_csv_path)
    w_norm = _norm3(gx, gy, gz)

    # 2) 读取 acc -> a_norm（可选，只用于更鲁棒的 cheating/tremor 也可后面拓展）
    a_norm = None
    if acc_csv_path is not None and os.path.exists(acc_csv_path):
        ax, ay, az = _read_3cols_xyz(acc_csv_path)
        a_norm = _norm3(ax, ay, az)

    # 3) 读取 EMG（默认用第一列）
    emg_signal = _read_first_col_as_1d(emg_csv_path)

    # 4) 分割 reps
    reps, thr = segment_reps_by_gyro(
        w_norm, fs=fs_imu, thr=seg_thr,
        min_gap_sec=seg_min_gap_sec, min_len_sec=seg_min_len_sec
    )

    # 5) 评分 + 疲劳曲线
    rep_scores, fatigue_curve, features, flags, summary = compute_scores(
        reps=reps,
        w_norm=w_norm,
        emg_signal=emg_signal,
        fs_imu=fs_imu,
        fs_emg=fs_emg,
        **score_kwargs
    )

    # 6) 报告
    error_flags = build_error_flags_from_flags(flags)
    report_text = generate_training_report(rep_scores, fatigue_curve, error_flags, summary=summary)

    out = {
        "reps": reps,
        "seg_thr": thr,
        "rep_scores": rep_scores,
        "fatigue_curve": fatigue_curve,
        "features": features,
        "flags": flags,
        "summary": summary,
        "paths": {
            "gyr": gyr_csv_path,
            "acc": acc_csv_path,
            "emg": emg_csv_path
        }
    }

    return out, report_text


def run_batch(
    sessions: list[dict],
    fs_imu: float = 100,
    fs_emg: float = 1000,
    **kwargs
):
    """
    批量跑多个 session（用于 train/val/test）

    sessions 例子：
    [
      {"gyr": ".../gyr_forearm.csv", "acc": ".../acc_forearm.csv", "emg": ".../anterior_deltoid.csv", "name":"P1"},
      ...
    ]

    返回：
    - results: list[dict] （每个session的 out）
    - reports:  list[str] （每个session的报告文本）
    """
    results = []
    reports = []

    for s in sessions:
        gyr = s["gyr"]
        emg = s["emg"]
        acc = s.get("acc", None)

        out, rep = run_session(
            gyr_csv_path=gyr,
            emg_csv_path=emg,
            acc_csv_path=acc,
            fs_imu=fs_imu,
            fs_emg=fs_emg,
            **kwargs
        )

        # 附加 session 名称（可选）
        if "name" in s:
            out["name"] = s["name"]

        results.append(out)
        reports.append(rep)

    return results, reports
