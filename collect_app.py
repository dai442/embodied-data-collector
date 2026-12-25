import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import tkinter as tk
from PIL import Image, ImageTk
import time
import numpy as np
import h5py
import glob
import ctypes

try:
    import pygame
    pygame.init()
    pygame.joystick.init()
except:
    pygame = None

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from virtual_arm_draw import draw_virtual_arm
from virtual_face_draw import draw_virtual_face
from face_features import compute_face_features

MODEL_PATH = "face_landmarker.task"

user32 = ctypes.windll.user32
VK = {
    'w': 0x57, 's': 0x53, 'a': 0x41, 'd': 0x44,
    'e': 0x45, 'space': 0x20,
    'r': 0x52, 'q': 0x51, 'esc': 0x1B,
}

def key_down(k):
    return (user32.GetAsyncKeyState(VK[k]) & 0x8000) != 0


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("具身数据采集工具（机械臂 + 人脸表情）")
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("摄像头打开失败")
            exit()

        self.mode = tk.StringVar(value="keyboard")
        self.recording = False
        self.frames, self.actions, self.timestamps, self.face_feats = [], [], [], []
        self.split_points = []
        self.MAX_FRAMES = 3000

        self.joint_angle = 0.0

        self.joystick = None
        self.joy_connected = False

        # 初始化人脸检测
        self.landmarker = None
        self.frame_ts = 0
        if os.path.exists(MODEL_PATH):
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
        else:
            print("缺少 face_landmarker.task，人脸检测将被跳过")

        self.prev_space = self.prev_r = self.prev_q = self.prev_esc = False
        self.prev_e = self.prev_a = self.prev_b = self.prev_y = False

        top = tk.Frame(root)
        top.pack(pady=5)
        tk.Radiobutton(top, text="键盘 WASD", variable=self.mode, value="keyboard",
                       command=self.update_status).pack(side=tk.LEFT)
        tk.Radiobutton(top, text="手柄", variable=self.mode, value="joystick",
                       command=self.update_status).pack(side=tk.LEFT)

        self.btn_rec = tk.Button(top, text="开始录制 (空格 / 手柄A)", command=self.toggle_record, width=22)
        self.btn_rec.pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="回放最新 (R)", command=self.play_latest, width=12).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="质检最新 (Q)", command=self.qa_latest, width=12).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="刷新手柄", command=self.refresh_joystick, width=10).pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(root, text="就绪")
        self.status.pack()

        self.video_label = tk.Label(root)
        self.video_label.pack()

        self.refresh_joystick()
        self.update_status()
        self.update_frame()

    def refresh_joystick(self):
        self.joystick = None
        self.joy_connected = False
        if pygame is not None:
            try:
                pygame.joystick.quit()
                pygame.joystick.init()
                if pygame.joystick.get_count() > 0:
                    self.joystick = pygame.joystick.Joystick(0)
                    self.joy_connected = True
                    print("手柄已连接:", self.joystick.get_name())
                else:
                    print("未检测到手柄")
            except Exception as e:
                print("手柄初始化失败:", e)
        self.update_status()

    def update_status(self, extra=""):
        joy_text = "已连接" if self.joy_connected else "未连接"
        mode_text = "键盘" if self.mode.get() == "keyboard" else "手柄"
        base = f"模式:{mode_text} | 手柄:{joy_text} | 空格/A:录制  E/Y:切分  R:回放  Q:质检  Esc/B:退出"
        if extra:
            base += f" | {extra}"
        self.status.config(text=base)

    def toggle_record(self):
        self.recording = not self.recording
        if self.recording:
            self.frames, self.actions, self.timestamps, self.face_feats = [], [], [], []
            self.split_points = []
            self.btn_rec.config(text="停止录制 (空格 / 手柄A)")
            self.update_status("录制中...")
            print("开始录制")
        else:
            self.btn_rec.config(text="开始录制 (空格 / 手柄A)")
            self.update_status(f"停止，共 {len(self.frames)} 帧，切分点 {len(self.split_points)}")
            self.save_data()
            print("停止录制")

    def save_data(self):
        if len(self.frames) == 0:
            return
        prefix = "stream" if self.mode.get() == "keyboard" else "episode"
        base_ts = int(time.time())

        splits = self.split_points + [len(self.frames)]
        start = 0
        ep_idx = 0
        for end in splits:
            if end <= start:
                continue
            ep_frames = np.stack(self.frames[start:end], axis=0)
            ep_actions = np.array(self.actions[start:end], dtype=np.float32)
            ep_ts = np.array(self.timestamps[start:end], dtype=np.float64)
            ep_face = np.array(self.face_feats[start:end], dtype=np.float32)

            h5_path = os.path.join("data", f"{prefix}_{base_ts}_{ep_idx:03d}.h5")
            with h5py.File(h5_path, "w") as f:
                f.create_dataset("images", data=ep_frames)
                f.create_dataset("actions", data=ep_actions)
                f.create_dataset("timestamps", data=ep_ts)
                f.create_dataset("face_features", data=ep_face)
            print(f"保存 episode {ep_idx}: {len(ep_frames)} 帧 -> {h5_path}")
            ep_idx += 1
            start = end

        self.update_status(f"切分保存完成，共 {ep_idx} 段")

    def play_latest(self):
        files = glob.glob("data/*.h5")
        if not files:
            print("没有数据")
            return
        print("回放最新...")
        os.system("python play_stream.py")

    def qa_latest(self):
        print("质检最新...")
        os.system("python qa_report.py")

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        ts = time.perf_counter()

        space_now = key_down('space')
        r_now = key_down('r')
        q_now = key_down('q')
        esc_now = key_down('esc')
        e_now = key_down('e')

        if space_now and not self.prev_space:
            self.toggle_record()
        if r_now and not self.prev_r:
            self.play_latest()
        if q_now and not self.prev_q:
            self.qa_latest()
        if esc_now and not self.prev_esc:
            self.safe_exit()

        if e_now and not self.prev_e and self.recording:
            self.split_points.append(len(self.frames))
            print(f"键盘切分点 @ 第 {len(self.frames)} 帧")
            self.update_status(f"切分点 {len(self.split_points)}")

        self.prev_space = space_now
        self.prev_r = r_now
        self.prev_q = q_now
        self.prev_esc = esc_now
        self.prev_e = e_now

        action = np.zeros(2, dtype=np.float32)
        if self.joystick is not None and pygame:
            try:
                pygame.event.pump()
                a_now = self.joystick.get_button(0) == 1
                b_now = self.joystick.get_button(1) == 1
                y_now = self.joystick.get_button(3) == 1

                if a_now and not self.prev_a:
                    self.toggle_record()
                if b_now and not self.prev_b:
                    print("手柄 B 退出")
                    self.safe_exit()

                if y_now and not self.prev_y and self.recording:
                    self.split_points.append(len(self.frames))
                    print(f"手柄切分点 @ 第 {len(self.frames)} 帧")
                    self.update_status(f"切分点 {len(self.split_points)}")

                self.prev_a = a_now
                self.prev_b = b_now
                self.prev_y = y_now

                if self.mode.get() == "joystick":
                    v0 = self.joystick.get_axis(1)
                    v1 = self.joystick.get_axis(0)
                    action[0] = 0.0 if abs(v0) < 0.15 else float(v0)
                    action[1] = 0.0 if abs(v1) < 0.15 else float(v1)
            except Exception as e:
                print("手柄异常断开:", e)
                self.joy_connected = False
                self.joystick = None
                self.update_status("手柄已断开")
        else:
            if pygame is not None and int(ts) % 2 == 0:
                if pygame.joystick.get_count() > 0 and not self.joy_connected:
                    self.refresh_joystick()

        if self.mode.get() == "keyboard":
            if key_down('w'): action[0] = 1.0
            if key_down('s'): action[0] = -1.0
            if key_down('a'): action[1] = -1.0
            if key_down('d'): action[1] = 1.0

        # 人脸特征（7维）
        feats = {
            "eye_open": 0.5, "mouth_open": 0.2, "mouth_smile": 0.2,
            "head_yaw": 0.0, "head_pitch": 0.0,
            "brow_raise": 0.0, "brow_tilt": 0.0
        }
        if self.landmarker is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self.frame_ts += 33
            result = self.landmarker.detect_for_video(mp_image, self.frame_ts)
            if result.face_landmarks:
                h, w = frame.shape[:2]
                face_lms = result.face_landmarks[0]
                feats = compute_face_features(face_lms, w, h)

        if self.recording and len(self.frames) < self.MAX_FRAMES:
            self.frames.append(frame.copy())
            self.actions.append(action)
            self.timestamps.append(ts)
            self.face_feats.append([
                feats["eye_open"], feats["mouth_open"], feats["mouth_smile"],
                feats["head_yaw"], feats["head_pitch"],
                feats["brow_raise"], feats["brow_tilt"]
            ])

        disp = frame.copy()
        color = (0, 0, 255) if self.recording else (0, 255, 0)
        cv2.putText(disp, f"REC: {self.recording}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(disp, f"frames: {len(self.frames)} splits: {len(self.split_points)}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        self.joint_angle += float(action[1]) * 0.05
        arm_canvas = np.zeros((disp.shape[0], 280, 3), dtype=np.uint8)
        draw_virtual_arm(arm_canvas, action, self.joint_angle)

        face_canvas = np.zeros((disp.shape[0], 320, 3), dtype=np.uint8)
        draw_virtual_face(face_canvas, feats)

        combined = np.hstack((disp, arm_canvas, face_canvas))

        rgb_out = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_out)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(15, self.update_frame)

    def safe_exit(self):
        if self.recording:
            print("退出前自动保存当前录制...")
            self.recording = False
            self.save_data()

        print("安全退出...")
        try:
            self.cap.release()
        except:
            pass
        try:
            self.root.destroy()
        except:
            pass
        os._exit(0)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    root = tk.Tk()
    app = App(root)
    root.mainloop()