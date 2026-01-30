# -*- coding: utf-8 -*-
"""
report.py
---------------------------------
训练报告生成模块（自然语言总结 + 可选保存）
"""

from __future__ import annotations
import numpy as np


def fatigue_level_from_pct(min_fatigue_pct: float) -> str:
    """根据 Fatigue% 最低值划分疲劳等级"""
    if not np.isfinite(min_fatigue_pct):
        return "未知"
    if min_fatigue_pct >= 90:
        return "无明显疲劳"
    if min_fatigue_pct >= 80:
        return "轻度疲劳"
    if min_fatigue_pct >= 70:
        return "明显疲劳"
    return "接近力竭"


def build_error_flags_from_flags(flags: dict) -> dict:
    """
    把 score.py 输出的 flags（四个0/1数组）转成计数字典
    """
    return {
        "Cheating": int(np.sum(flags.get("cheat", 0))),
        "Ecc too fast": int(np.sum(flags.get("ecc_bad", 0))),
        "ROM low": int(np.sum(flags.get("rom_bad", 0))),
        "Tremor": int(np.sum(flags.get("tremor", 0))),
    }


def generate_training_report(rep_scores, fatigue_curve, error_flags: dict, summary: dict | None = None) -> str:
    """
    生成一份训练总结报告（文本）
    - rep_scores: (n,)
    - fatigue_curve: (n,) Fatigue%（基于MNF归一化）
    - error_flags: {"Cheating":x, ...}
    - summary: 可选（你 compute_scores 的 summary 直接传进来）
    """
    rep_scores = np.asarray(rep_scores).reshape(-1)
    fatigue_curve = np.asarray(fatigue_curve).reshape(-1)

    n = int(rep_scores.size)
    avg_score = float(np.mean(rep_scores)) if n else float("nan")
    min_score = float(np.min(rep_scores)) if n else float("nan")

    min_fatigue = float(np.nanmin(fatigue_curve)) if fatigue_curve.size else float("nan")
    level = fatigue_level_from_pct(min_fatigue)

    # 主问题
    main_problem = "无明显错误"
    if error_flags and sum(error_flags.values()) > 0:
        main_problem = max(error_flags.items(), key=lambda kv: kv[1])[0]

    lines = []
    lines.append("📊 智能训练评估报告")
    lines.append("")
    lines.append("【基本信息】")
    lines.append(f"- 完成动作总数：{n} 次")
    lines.append("")
    lines.append("【动作质量评估】")
    lines.append(f"- 平均动作质量得分：{avg_score:.1f} / 100")
    lines.append(f"- 最低动作质量得分：{min_score:.1f} / 100")

    if summary is not None:
        # 可选：把summary里的关键指标补充进去
        if "mean_score" in summary:
            lines.append(f"- （summary）平均得分：{float(summary['mean_score']):.1f}")
        if "fatigue_min_pct" in summary:
            lines.append(f"- （summary）最低疲劳指数：{float(summary['fatigue_min_pct']):.1f}%")

    lines.append("")
    lines.append("【疲劳评估】")
    lines.append(f"- 最低疲劳指数：{min_fatigue:.1f}%")
    lines.append(f"- 当前疲劳等级：{level}")
    lines.append("")
    lines.append("【动作错误统计】")
    for k, v in error_flags.items():
        lines.append(f"- {k}: {int(v)} 次")
    lines.append("")
    lines.append("【综合判断】")
    lines.append(f"- 当前训练阶段主要问题：{main_problem}")

    # 建议策略
    if level in ["明显疲劳", "接近力竭"]:
        advice = "建议延长组间休息或降低训练负荷，避免动作变形与运动损伤。"
    elif main_problem in ["Ecc too fast", "ROM low"]:
        advice = "建议放慢下放速度，并尽量完成全程动作，提高训练质量。"
    elif main_problem == "Cheating":
        advice = "检测到疑似借力动作：建议降低重量或提高动作控制，避免惯性代偿。"
    elif main_problem == "Tremor":
        advice = "检测到抖动/不稳定：建议停止本组或降低负荷，避免疲劳导致的动作失控。"
    else:
        advice = "整体训练质量良好，可保持当前训练节奏。"

    lines.append("")
    lines.append("【训练建议】")
    lines.append(advice)

    return "\n".join(lines)


def save_report_text(report: str, out_path: str) -> None:
    """保存报告到 txt 文件"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
