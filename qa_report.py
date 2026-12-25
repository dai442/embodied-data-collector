import h5py
import numpy as np
import glob
import json
import os

# 1. 找最新的 h5 文件（按修改时间）
files = glob.glob("data/*.h5")
if not files:
    print("没有找到 h5 文件，先录一段")
    exit()

latest_h5 = max(files, key=os.path.getmtime)
print("正在质检:", latest_h5)

# 判断数据来源
if os.path.basename(latest_h5).startswith("joy_"):
    source = "joystick"
elif os.path.basename(latest_h5).startswith("stream_"):
    source = "keyboard"
else:
    source = "unknown"

# 2. 读数据
with h5py.File(latest_h5, "r") as f:
    images = f["images"][:]
    timestamps = f["timestamps"][:]
    actions = f["actions"][:]

N = len(images)

report = {
    "file": latest_h5,
    "source": source,
    "total_frames": int(N),
    "fps": None,
    "drop_frames": [],
    "jitter_frames": [],
    "out_of_bounds_frames": [],
    "drop_count": 0,
    "jitter_count": 0,
    "oob_count": 0,
    "drop_ratio": 0.0,
    "jitter_ratio": 0.0,
    "passed": True
}

# 3. 丢帧检测（阈值 1.8 倍平均间隔）
if len(timestamps) > 1:
    diffs = np.diff(timestamps) * 1000  # ms
    avg_ms = float(diffs.mean())
    report["fps"] = round(1000.0 / avg_ms, 1)
    drop_idx = np.where(diffs > avg_ms * 1.8)[0] + 1
    report["drop_frames"] = drop_idx.tolist()
    report["drop_count"] = len(drop_idx)

# 4. 抖动检测（相邻动作变化 > 1.5）
if N > 1:
    act_diff = np.linalg.norm(np.diff(actions, axis=0), axis=1)
    jitter_idx = np.where(act_diff > 1.5)[0] + 1
    report["jitter_frames"] = jitter_idx.tolist()
    report["jitter_count"] = len(jitter_idx)

# 5. 越界检测（动作绝对值 > 1.2）
oob_mask = np.any(np.abs(actions) > 1.2, axis=1)
oob_idx = np.where(oob_mask)[0]
report["out_of_bounds_frames"] = oob_idx.tolist()
report["oob_count"] = len(oob_idx)

# 6. 计算比例
drop_ratio = report["drop_count"] / N if N > 0 else 0
jitter_ratio = report["jitter_count"] / N if N > 0 else 0
report["drop_ratio"] = round(drop_ratio, 3)
report["jitter_ratio"] = round(jitter_ratio, 3)

# 7. 综合判定是否通过
# 条件：越界必须为0，丢帧率<10%，抖动率<5%，帧率>=15
passed = (
    report["oob_count"] == 0
    and drop_ratio < 0.10
    and jitter_ratio < 0.05
    and (report["fps"] is not None and report["fps"] >= 15)
)
report["passed"] = passed

# 8. 保存报告
os.makedirs("data", exist_ok=True)
report_path = os.path.join("data", f"qa_report_{source}.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

with open(os.path.join("data", "qa_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

# 9. 打印摘要
print("=== 质检摘要 ===")
print("数据来源:", source)
print("总帧数:", N, "平均帧率:", report["fps"], "FPS")
print(f"丢帧: {report['drop_count']} 次 ({drop_ratio*100:.1f}%) 帧号: {report['drop_frames']}")
print(f"抖动: {report['jitter_count']} 次 ({jitter_ratio*100:.1f}%) 帧号: {report['jitter_frames']}")
print(f"越界: {report['oob_count']} 次 帧号: {report['out_of_bounds_frames']}")
print("是否合格:", "通过" if report["passed"] else "不通过")
print("报告已保存:", report_path)