import h5py
import numpy as np
import glob
import os
import json
import pandas as pd
import cv2

# 1. 找所有 h5，按时间排序
h5_files = sorted(glob.glob("data/*.h5"), key=os.path.getmtime)
if not h5_files:
    print("没有找到 .h5 文件")
    exit()

export_root = os.path.join("data", "lerobot_export")
meta_dir = os.path.join(export_root, "meta")
data_dir = os.path.join(export_root, "data", "chunk-000")
os.makedirs(meta_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

episodes_meta = []
total_frames = 0
ep_idx = 0

for h5_path in h5_files:
    # 先检查是否包含 actions 和 images
    try:
        with h5py.File(h5_path, "r") as f:
            keys = list(f.keys())
            if not ("images" in keys and "actions" in keys and "timestamps" in keys):
                print("跳过不完整文件:", h5_path, "keys:", keys)
                continue
            images = f["images"][:]
            actions = f["actions"][:]
            timestamps = f["timestamps"][:]
    except Exception as e:
        print("跳过损坏文件:", h5_path, e)
        continue

    n = len(images)
    if n == 0:
        continue

    # 保存图像到 videos
    video_dir = os.path.join(export_root, "videos", f"episode_{ep_idx:06d}")
    os.makedirs(video_dir, exist_ok=True)

    rows = []
    for i in range(n):
        img_rel = f"videos/episode_{ep_idx:06d}/frame_{i:04d}.jpg"
        cv2.imwrite(os.path.join(export_root, img_rel), images[i])
        rows.append({
            "frame_index": i,
            "timestamp": float(timestamps[i]),
            "action_0": float(actions[i][0]),
            "action_1": float(actions[i][1]),
            "image_shape_h": int(images[i].shape[0]),
            "image_shape_w": int(images[i].shape[1]),
            "image_path": img_rel
        })

    df = pd.DataFrame(rows)
    parquet_path = os.path.join(data_dir, f"episode_{ep_idx:06d}.parquet")
    df.to_parquet(parquet_path, index=False)

    episodes_meta.append({
        "episode_index": ep_idx,
        "tasks": ["teleop_demo"],
        "length": n,
        "source_file": h5_path
    })
    total_frames += n
    print(f"导出 episode {ep_idx}: {n} 帧 -> {parquet_path}")
    ep_idx += 1

# 写 info.json
info = {
    "codebase_version": "v2.0",
    "robot_type": "teleop_camera",
    "total_episodes": len(episodes_meta),
    "total_frames": total_frames,
    "fps": 30,
    "features": {
        "frame_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float64", "shape": [1]},
        "action_0": {"dtype": "float32", "shape": [1]},
        "action_1": {"dtype": "float32", "shape": [1]},
        "image_path": {"dtype": "string", "shape": [1]}
    }
}
with open(os.path.join(meta_dir, "info.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

# 写 episodes.jsonl
with open(os.path.join(meta_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
    for ep in episodes_meta:
        f.write(json.dumps(ep, ensure_ascii=False) + "\n")

print("LeRobot 导出完成:", export_root)
print("总 episodes:", len(episodes_meta), "总帧数:", total_frames)