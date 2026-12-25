import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import h5py
import numpy as np
import glob
from virtual_arm_draw import draw_virtual_arm
from virtual_face_draw import draw_virtual_face

files = glob.glob("data/*.h5")
if not files:
    print("没有找到 h5 文件，先录一段")
    exit()

latest_h5 = max(files, key=os.path.getmtime)
print("正在打开:", latest_h5)

with h5py.File(latest_h5, "r") as f:
    images = f["images"][:]
    timestamps = f["timestamps"][:]
    actions = f["actions"][:]
    has_face = "face_features" in f
    face_features = f["face_features"][:] if has_face else None

N = len(images)
print("总帧数:", N, "含人脸特征:", has_face)

bad_drop = set()
if len(timestamps) > 1:
    diffs = np.diff(timestamps) * 1000
    avg_ms = diffs.mean()
    print(f"平均帧间隔: {avg_ms:.1f} ms (约 {1000/avg_ms:.1f} FPS)")
    drop_idx = np.where(diffs > avg_ms * 1.8)[0] + 1
    bad_drop = set(drop_idx.tolist())

bad_jitter = set()
if N > 1:
    act_diff = np.linalg.norm(np.diff(actions, axis=0), axis=1)
    jitter_idx = np.where(act_diff > 1.5)[0] + 1
    bad_jitter = set(jitter_idx.tolist())

oob_mask = np.any(np.abs(actions) > 1.2, axis=1)
bad_oob = set(np.where(oob_mask)[0].tolist())

print("开始回放，按 Q 提前退出")
joint_angle = 0.0

for i in range(N):
    frame = images[i].copy()
    action = actions[i]
    joint_angle += float(action[1]) * 0.05

    if has_face:
        feats = {
            "eye_open": float(face_features[i][0]),
            "mouth_open": float(face_features[i][1]),
            "mouth_smile": float(face_features[i][2]),
            "head_yaw": float(face_features[i][3]),
            "head_pitch": float(face_features[i][4]),
        }
    else:
        feats = {
            "eye_open": 0.5, "mouth_open": 0.2, "mouth_smile": 0.2,
            "head_yaw": 0.0, "head_pitch": 0.0
        }

    bad = (i in bad_drop) or (i in bad_jitter) or (i in bad_oob)
    color = (0, 0, 255) if bad else (0, 255, 255)
    cv2.putText(frame, f"frame {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    arm_canvas = np.zeros((frame.shape[0], 280, 3), dtype=np.uint8)
    draw_virtual_arm(arm_canvas, action, joint_angle)

    face_canvas = np.zeros((frame.shape[0], 320, 3), dtype=np.uint8)
    draw_virtual_face(face_canvas, feats)

    combined = np.hstack((frame, arm_canvas, face_canvas))
    cv2.imshow("Playback QA + Arm + Face", combined)

    if i < N - 1:
        dt = timestamps[i + 1] - timestamps[i]
        wait_ms = max(int(dt * 1000), 1)
    else:
        wait_ms = 30

    if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print("回放结束")