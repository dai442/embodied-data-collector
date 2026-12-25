import cv2
import numpy as np


def draw_virtual_arm(canvas, action, joint_angle):
    """
    canvas: BGR 图像，原地绘制
    action: [上下, 左右] 范围 -1~1
    joint_angle: 大臂累积旋转角
    """
    h, w = canvas.shape[:2]
    canvas[:] = (32, 32, 38)  # 深灰蓝背景

    # 网格
    grid_color = (55, 55, 65)
    for x in range(0, w, 40):
        cv2.line(canvas, (x, 0), (x, h), grid_color, 1)
    for y in range(0, h, 40):
        cv2.line(canvas, (0, y), (w, y), grid_color, 1)

    # 地面
    ground_y = int(h * 0.86)
    cv2.line(canvas, (0, ground_y), (w, ground_y), (90, 90, 105), 2)

    # 底座
    base_x = w // 2
    base_top_y = ground_y - 26
    base_pts = np.array([
        [base_x - 42, ground_y],
        [base_x + 42, ground_y],
        [base_x + 28, base_top_y],
        [base_x - 28, base_top_y]
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [base_pts], (75, 80, 90))
    cv2.polylines(canvas, [base_pts], True, (140, 145, 160), 2)

    # 机械臂关节计算
    L1, L2 = 110, 90
    theta1 = -np.pi / 2 + joint_angle
    theta2 = theta1 + action[0] * 0.85

    p0 = (base_x, base_top_y)
    p1 = (int(p0[0] + L1 * np.cos(theta1)), int(p0[1] + L1 * np.sin(theta1)))
    p2 = (int(p1[0] + L2 * np.cos(theta2)), int(p1[1] + L2 * np.sin(theta2)))

    # 地面阴影
    shadow = np.zeros_like(canvas)
    cv2.ellipse(shadow, (base_x, ground_y + 4), (85, 10), 0, 0, 360, (0, 0, 0), -1)
    canvas[:] = cv2.addWeighted(canvas, 1.0, shadow, 0.35, 0)

    # 连杆函数
    def draw_link(img, pt1, pt2, thickness, base_col, border_col, highlight_col):
        cv2.line(img, pt1, pt2, border_col, thickness + 6, cv2.LINE_AA)
        cv2.line(img, pt1, pt2, base_col, thickness, cv2.LINE_AA)
        hx = pt1[0] + (pt2[0] - pt1[0]) // 4
        hy = pt1[1] + (pt2[1] - pt1[1]) // 4
        hx2 = pt1[0] + 3 * (pt2[0] - pt1[0]) // 4
        hy2 = pt1[1] + 3 * (pt2[1] - pt1[1]) // 4
        cv2.line(img, (hx, hy - 2), (hx2, hy2 - 2), highlight_col,
                 max(2, thickness // 4), cv2.LINE_AA)

    # 大臂、小臂
    draw_link(canvas, p0, p1, 22, (95, 110, 135), (40, 45, 55), (165, 190, 220))
    draw_link(canvas, p1, p2, 16, (80, 145, 180), (35, 55, 65), (175, 235, 255))

    # 关节
    def draw_joint(img, pt, r, col_core, col_glow):
        cv2.circle(img, pt, r + 5, col_glow, -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, col_core, -1, cv2.LINE_AA)
        cv2.circle(img, pt, max(2, r // 2), (240, 240, 245), -1, cv2.LINE_AA)

    draw_joint(canvas, p0, 13, (95, 105, 125), (55, 90, 110))
    draw_joint(canvas, p1, 11, (85, 155, 195), (45, 115, 145))

    # 末端夹爪
    claw_open = 12 + action[0] * 8
    for sign in (-1, 1):
        perp = theta2 + np.pi / 2 * sign
        jaw_len = 26
        tip_x = int(p2[0] + jaw_len * np.cos(theta2) + (claw_open * 0.5) * np.cos(perp))
        tip_y = int(p2[1] + jaw_len * np.sin(theta2) + (claw_open * 0.5) * np.sin(perp))
        cv2.line(canvas, p2, (tip_x, tip_y), (230, 235, 245), 4, cv2.LINE_AA)

    cv2.circle(canvas, p2, 9, (235, 240, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, p2, 5, (0, 180, 255), -1, cv2.LINE_AA)

    # 文字 & 指示条
    cv2.putText(canvas, "Virtual Arm", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 210, 220), 2, cv2.LINE_AA)

    # 上下指示条
    bar_x, bar_y, bar_h = 20, 50, 100
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + 10, bar_y + bar_h), (65, 65, 75), -1)
    mid_y = bar_y + bar_h // 2
    cv2.line(canvas, (bar_x - 2, mid_y), (bar_x + 12, mid_y), (120, 120, 130), 1)
    val = float(np.clip(action[0], -1, 1))
    fill_h = int((bar_h // 2) * abs(val))
    if val >= 0:
        cv2.rectangle(canvas, (bar_x, mid_y - fill_h), (bar_x + 10, mid_y), (0, 200, 255), -1)
    else:
        cv2.rectangle(canvas, (bar_x, mid_y), (bar_x + 10, mid_y + fill_h), (0, 200, 255), -1)

    # 左右指示条
    hb_x, hb_y, hb_w = 45, h - 30, 100
    cv2.rectangle(canvas, (hb_x, hb_y), (hb_x + hb_w, hb_y + 10), (65, 65, 75), -1)
    mid_x = hb_x + hb_w // 2
    cv2.line(canvas, (mid_x, hb_y - 2), (mid_x, hb_y + 12), (120, 120, 130), 1)
    val2 = float(np.clip(action[1], -1, 1))
    fill_w = int((hb_w // 2) * abs(val2))
    if val2 >= 0:
        cv2.rectangle(canvas, (mid_x, hb_y), (mid_x + fill_w, hb_y + 10), (0, 255, 150), -1)
    else:
        cv2.rectangle(canvas, (mid_x - fill_w, hb_y), (mid_x, hb_y + 10), (0, 255, 150), -1)

    cv2.putText(canvas, f"Y:{action[0]:+.2f}  X:{action[1]:+.2f}", (14, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 180, 190), 1, cv2.LINE_AA)


# 单独测试入口
if __name__ == "__main__":
    canvas = np.zeros((480, 300, 3), dtype=np.uint8)
    angle = 0.0
    print("独立测试：按 Q 退出")
    while True:
        action = np.array([0.2, 0.0], dtype=np.float32)
        angle += 0.01
        draw_virtual_arm(canvas, action, angle)
        cv2.imshow("Virtual Arm Test", canvas)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()