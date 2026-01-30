def segment_reps_by_gyro(w_norm, fs=100, thr=None, min_gap_sec=0.3, min_len_sec=0.3):    
"""
    用角速度幅值分割 rep：
    - Start: w_norm 从低 -> 高
    - End:   w_norm 从高 -> 低
    - Peak:  区间最大值
    """    
import numpy as np    
    w_norm = np.asarray(w_norm)
    if thr is None:
        thr = np.percentile(w_norm, 70)   # 自适应阈值（稳）
    moving = w_norm > thr
    start_idx = np.where((moving[1:] == 1) & (moving[:-1] == 0))[0] + 1
    end_idx   = np.where((moving[1:] == 0) & (moving[:-1] == 1))[0] + 1
    reps = []
    min_gap = int(min_gap_sec * fs)
    min_len = int(min_len_sec * fs)
    last_end = -10**9
    j = 0    
for s in start_idx:        
if s - last_end < min_gap:            
continue        
while j < len(end_idx) and end_idx[j] < s:
            j += 1        
if j < len(end_idx):
            e = end_idx[j]            
if e - s >= min_len:
                peak = np.argmax(w_norm[s:e]) + s
                reps.append((s, peak, e))
                last_end = e
            j += 1
    return reps, thr