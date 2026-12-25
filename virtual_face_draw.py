import cv2
import numpy as np


def draw_virtual_face(canvas, feats):
    h, w = canvas.shape[:2]
    canvas[:] = (32, 34, 40)

    for x in range(0, w, 40):
        cv2.line(canvas, (x, 0), (x, h), (44, 46, 54), 1)
    for y in range(0, h, 40):
        cv2.line(canvas, (0, y), (w, y), (44, 46, 54), 1)

    eye_open = float(np.clip(feats.get("eye_open", 0.7), 0, 1))
    mouth_open = float(np.clip(feats.get("mouth_open", 0.1), 0, 1))
    smile = float(np.clip(feats.get("mouth_smile", 0.4), 0, 1))
    yaw = float(np.clip(feats.get("head_yaw", 0.0), -1, 1))
    pitch = float(np.clip(feats.get("head_pitch", 0.0), -1, 1))
    brow_raise = float(np.clip(feats.get("brow_raise", 0.0), -1, 1))
    brow_tilt = float(np.clip(feats.get("brow_tilt", 0.0), -1, 1))

    cx = int(w * 0.5 + yaw * 18)
    cy = int(h * 0.48 - pitch * 12)
    r = int(min(w, h) * 0.30)

    FACE_BLUE = (245, 210, 160)
    EDGE_BLUE = (200, 160, 110)

    # 蓝色圆脸
    cv2.circle(canvas, (cx + 5, cy + 6), r + 4, (20, 22, 26), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, FACE_BLUE, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, EDGE_BLUE, 2, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx - r // 3, cy - r // 3),
                (r // 3, r // 5), -30, 0, 360, (255, 235, 200), -1, cv2.LINE_AA)

    # 眼睛参数
    eye_y = int(cy - r * 0.18)
    eye_dx = int(r * 0.40)
    eye_r = max(4, int(r * 0.10))

    # 眉毛（不再斜得离谱，随 brow_raise 上下、brow_tilt 轻微倾斜）
    brow_y = eye_y - int(r * 0.35) - int(brow_raise * r * 0.18)
    brow_len = int(r * 0.26)
    for sign in (-1, 1):
        bx = int(cx + sign * eye_dx)
        tilt_px = int(brow_tilt * r * 0.06)
        if sign < 0:
            p1 = (bx - brow_len // 2, brow_y + tilt_px)
            p2 = (bx + brow_len // 2, brow_y - tilt_px)
        else:
            p1 = (bx - brow_len // 2, brow_y - tilt_px)
            p2 = (bx + brow_len // 2, brow_y + tilt_px)
        cv2.line(canvas, p1, p2, (45, 40, 38), 4, cv2.LINE_AA)

    # 眼睛
    for sign in (-1, 1):
        ex = int(cx + sign * eye_dx + yaw * 8)
        ey = int(eye_y - pitch * 6)

        if eye_open < 0.25:
            cv2.ellipse(canvas, (ex, ey), (eye_r * 2, eye_r),
                        0, 180, 360, (40, 35, 30), 4, cv2.LINE_AA)
        else:
            rr = max(3, int(eye_r * (0.7 + 0.3 * eye_open)))
            cv2.circle(canvas, (ex, ey), rr, (35, 32, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, (ex - rr // 3, ey - rr // 3),
                       max(1, rr // 3), (255, 255, 255), -1, cv2.LINE_AA)

    # 嘴巴
    mouth_y = int(cy + r * 0.38 - smile * 8)
    mouth_w = int(r * 0.35)
    open_h = int(r * 0.26 * mouth_open)

    if open_h < 4:
        cv2.ellipse(canvas, (cx, mouth_y - 8), (mouth_w, 12 + int(smile * 10)),
                    0, 15, 165, (40, 35, 30), 4, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (cx, mouth_y), (mouth_w, max(4, open_h)),
                    0, 0, 360, (40, 35, 30), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, mouth_y + open_h // 3),
                    (max(3, mouth_w // 2), max(2, open_h // 2)),
                    0, 0, 180, (150, 110, 120), -1, cv2.LINE_AA)

    # 底部数值
    cv2.putText(canvas, f"eye:{eye_open:.2f} mouth:{mouth_open:.2f} smile:{smile:.2f}",
                (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 180, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"brow_r:{brow_raise:+.2f} brow_t:{brow_tilt:+.2f}",
                (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 180, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"yaw:{yaw:+.2f} pitch:{pitch:+.2f}",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 180, 190), 1, cv2.LINE_AA)


if __name__ == "__main__":
    canvas = np.zeros((520, 420, 3), dtype=np.uint8)
    t = 0.0
    print("独立测试蓝色圆脸+眉毛，按 Q 退出")
    while True:
        t += 0.05
        feats = {
            "eye_open": 0.5 + 0.45 * np.sin(t),
            "mouth_open": max(0.0, 0.5 + 0.45 * np.sin(t * 1.3)),
            "mouth_smile": 0.5 + 0.4 * np.cos(t),
            "head_yaw": np.sin(t * 0.7),
            "head_pitch": np.cos(t * 0.5),
            "brow_raise": np.sin(t * 1.1),
            "brow_tilt": np.cos(t * 0.9),
        }
        draw_virtual_face(canvas, feats)
        cv2.imshow("Virtual Blue Face Test", canvas)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()