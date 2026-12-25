import numpy as np

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def compute_face_features(face_lms, w, h):
    pts = [(lm.x * w, lm.y * h) for lm in face_lms]

    # ---------- 眼睛 ----------
    left_eye_h = dist(pts[159], pts[145])
    left_eye_w = dist(pts[33], pts[133])
    right_eye_h = dist(pts[386], pts[374])
    right_eye_w = dist(pts[362], pts[263])

    eye_ratio = (
        left_eye_h / (left_eye_w + 1e-6)
        + right_eye_h / (right_eye_w + 1e-6)
    ) / 2
    eye_open = float(np.clip(eye_ratio / 0.35, 0.0, 1.0))

    # ---------- 嘴巴 ----------
    mouth_h = dist(pts[13], pts[14])
    mouth_w = dist(pts[61], pts[291])
    mouth_open = float(np.clip(mouth_h / (mouth_w + 1e-6) / 0.5, 0.0, 1.0))

    mouth_center_y = (pts[13][1] + pts[14][1]) / 2
    corner_y = (pts[61][1] + pts[291][1]) / 2
    smile_delta = (mouth_center_y - corner_y) / (mouth_w + 1e-6)
    mouth_smile = float(np.clip((smile_delta + 0.05) / 0.25, 0.0, 1.0))

    # ---------- 头部姿态 ----------
    nose = pts[1]
    left_eye_outer = pts[33]
    right_eye_outer = pts[263]
    eye_center_x = (left_eye_outer[0] + right_eye_outer[0]) / 2
    eye_center_y = (left_eye_outer[1] + right_eye_outer[1]) / 2
    eye_dist = dist(left_eye_outer, right_eye_outer) + 1e-6

    head_yaw = float(np.clip((nose[0] - eye_center_x) / eye_dist * 2.0, -1.0, 1.0))
    head_pitch = float(np.clip((nose[1] - eye_center_y) / eye_dist * 2.0, -1.0, 1.0))

    # ---------- 眉毛（自适应校准）----------
    left_brow_inner = pts[107]
    left_brow_mid = pts[105]
    left_brow_outer = pts[70]

    right_brow_inner = pts[336]
    right_brow_mid = pts[334]
    right_brow_outer = pts[300]

    left_eye_cy = (pts[159][1] + pts[145][1]) / 2
    right_eye_cy = (pts[386][1] + pts[374][1]) / 2

    left_d = left_eye_cy - left_brow_mid[1]
    right_d = right_eye_cy - right_brow_mid[1]
    brow_d = (left_d + right_d) / 2

    eye_h_ref = (left_eye_h + right_eye_h) / 2 + 1e-6

    ratio = brow_d / eye_h_ref
    brow_raise = float(np.clip((ratio - 1.4) / 0.7, -1.0, 1.0))

    left_tilt_raw = (left_brow_outer[1] - left_brow_inner[1]) / eye_h_ref
    right_tilt_raw = (right_brow_outer[1] - right_brow_inner[1]) / eye_h_ref
    brow_tilt = float(np.clip((left_tilt_raw - right_tilt_raw) / 2 / 0.6, -1.0, 1.0))

    return {
        "eye_open": eye_open,
        "mouth_open": mouth_open,
        "mouth_smile": mouth_smile,
        "head_yaw": head_yaw,
        "head_pitch": head_pitch,
        "brow_raise": brow_raise,
        "brow_tilt": brow_tilt,
    }