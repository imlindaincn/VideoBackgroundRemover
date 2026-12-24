# -*- coding: utf-8 -*-
"""
透明挂件制作工具（纯色抠像版）
--------------------------------------------------
功能：导入视频 → 选择要去除的纯色背景（白/黑/红/绿/蓝，可自定义取色）
      → 调容差/柔和度 → 实时预览 → 导出
导出能力：
  1) MOV（ProRes 4444 / qtrle，带 Alpha 通道，剪映/PR/达芬奇/直播伴侣可直接用）
  2) PNG 单帧透明图（当前预览帧）
  3) PNG 序列帧（每帧都是透明底，可自行合成任意格式）
说明：仅做“纯色背景色度键抠像”，不含 AI 人像分割。
      MP4(H.264) 不支持透明，因此透明视频只导出 MOV。
运行：python TransparentVideoMaker.py
打包exe（Windows）：pyinstaller -F -w TransparentVideoMaker.py
"""

import os
import sys
import queue
import shutil
import struct
import zlib
import base64
import tempfile
import threading
import traceback
import subprocess

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
PRESET_COLORS = {
    "白色": (255, 255, 255),
    "黑色": (0, 0, 0),
    "红色": (230, 30, 30),
    "绿色": (0, 200, 0),
    "蓝色": (30, 90, 230),
}

PREVIEW_BGS = {          # 预览时叠的底（仅用于检查边缘，不影响导出）
    "棋盘": None,
    "黑": (20, 20, 20),
    "白": (245, 245, 245),
    "灰": (128, 128, 128),
}

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv")


# ----------------------------------------------------------------------------
# 核心：色度键 LUT（32^3 查表，逐帧超快）
# ----------------------------------------------------------------------------
def build_key_lut(key_bgr, tolerance, softness, despill=True):
    """
    key_bgr: (B,G,R) 0-255
    tolerance 0~1 越大抠得越干净（也容易吃掉同色主体）
    softness  0~1 边缘羽化宽度
    返回 (lut_rgb_for_color, lut_alpha) 两个 32x32x32 数组，索引为 [r,g,b]
    """
    key = np.array([key_bgr[2], key_bgr[1], key_bgr[0]], dtype=np.float32) / 255.0
    n = 32
    axis = np.linspace(0, 1, n, dtype=np.float32)
    R, G, B = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb = np.stack([R, G, B], axis=-1)

    dist = np.sqrt(((rgb - key) ** 2).sum(-1))        # 到关键色的欧氏距离
    tol = max(float(tolerance), 1e-4)
    soft = max(float(softness), 1e-4)

    x = np.clip((dist - tol) / soft, 0.0, 1.0)
    alpha = x * x * (3.0 - 2.0 * x)                    # smoothstep

    if despill:
        # 把靠近关键色的像素向灰度拉，消除绿边/蓝边
        spill = np.clip(1.0 - dist / max(tol * 2.0, 1e-4), 0, 1)[..., None]
        gray = (rgb * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True)
        rgb = rgb * (1 - spill * 0.55) + gray * (spill * 0.55)

    lut_alpha = (alpha * 255).astype(np.uint8)
    lut_rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    # 转成按 BGR 索引更方便：shape (R,G,B)，调用时用 [r,g,b]
    return lut_rgb, lut_alpha


def key_frame(bgr, lut_rgb, lut_alpha):
    """对一帧 BGR 应用 LUT，返回 BGRA。"""
    r = (bgr[..., 2] >> 3).astype(np.int32)
    g = (bgr[..., 1] >> 3).astype(np.int32)
    b = (bgr[..., 0] >> 3).astype(np.int32)
    a = lut_alpha[r, g, b]
    R = lut_rgb[r, g, b, 0]
    G = lut_rgb[r, g, b, 1]
    Bc = lut_rgb[r, g, b, 2]
    return cv2.merge([Bc, G, R, a])


def composite(bgra, bg_rgb):
    """把 BGRA 合成到纯色/棋盘底上做预览，返回 BGR。"""
    h, w = bgra.shape[:2]
    if bg_rgb is None:
        tile = 16
        yy, xx = np.mgrid[0:h, 0:w]
        c = (((yy // tile) + (xx // tile)) % 2).astype(np.uint8) * 60 + 170
        bg = cv2.merge([c, c, c]).astype(np.float32)
    else:
        bg = np.zeros((h, w, 3), np.float32)
        bg[..., 0], bg[..., 1], bg[..., 2] = bg_rgb[2], bg_rgb[1], bg_rgb[0]
    a = bgra[..., 3:4].astype(np.float32) / 255.0
    out = bgra[..., :3].astype(np.float32) * a + bg * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def pick_key_color_from_frame(bgr, mode="edges"):
    """自动从一帧里估计最可能的纯色背景色（取四角/边缘中位色）。"""
    h, w = bgr.shape[:2]
    m = max(4, min(h, w) // 12)
    samples = np.concatenate([
        bgr[:m, :m].reshape(-1, 3), bgr[:m, -m:].reshape(-1, 3),
        bgr[-m:, :m].reshape(-1, 3), bgr[-m:, -m:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    med = np.median(samples, axis=0)
    # 找离中位数最近的一批再取均值，抗噪
    d = np.abs(samples - med).sum(-1)
    keep = samples[d <= np.quantile(d, 0.6)]
    return tuple(int(round(v)) for v in np.median(keep, axis=0))


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    base = os.path.dirname(os.path.abspath(getattr(sys, "frozen", False) and sys.executable or __file__))
    local = os.path.join(base, "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    return local if os.path.exists(local) else None


def human_size(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def encode_mov(frames_pattern, out, fps, w, h):
    """用 ffmpeg 把透明 PNG 序列编码为带 Alpha 的 MOV。"""
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("未找到 ffmpeg，请安装后重试（见运行说明）。")
    # 首选 ProRes 4444（透明、剪辑软件兼容最好）
    cmd = [ff, "-y", "-framerate", str(fps), "-i", frames_pattern,
           "-c:v", "prores_ks", "-profile:v", "4444",
           "-pix_fmt", "yuva444p10le", out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        # 回退 qtrle（兼容性最广的透明 RLE）
        cmd = [ff, "-y", "-framerate", str(fps), "-i", frames_pattern,
               "-c:v", "qtrle", "-pix_fmt", "argb", out]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("MOV 编码失败：" + p.stderr[-400:])
    return out


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("透明挂件制作工具 · 纯色抠像版")
        self.geometry("1000x800")
        self.minsize(880, 660)

        # 状态变量
        self.video_path = tk.StringVar()
        self.file_size = tk.StringVar(value="文件大小：—")
        self.key_name = tk.StringVar(value="绿色")
        self.custom_key = None                 # 自定义取色 (B,G,R)
        self.tolerance = tk.DoubleVar(value=0.15)
        self.softness = tk.DoubleVar(value=0.015)
        self.despill = tk.BooleanVar(value=True)
        self.preview_bg = tk.StringVar(value="棋盘")
        self.status = tk.StringVar(value="就绪")
        self.progress = tk.DoubleVar(value=0)
        self.preview_info = tk.StringVar(value="")
        self.cur_frame_idx = tk.IntVar(value=0)
        self.total_frames = 0
        self.fps = 30.0

        self._lut = None
        self._cap = None
        self._frame = None                     # 当前预览帧(BGR)
        self._bgra = None                      # 抠好的 BGRA
        self._stop = threading.Event()
        self._q = queue.Queue()
        self._tkimg = None

        self._build_ui()
        self._refresh_lut()
        self.after(80, self._poll)

    # ------------------------------ UI ------------------------------
    def _build_ui(self):
        pad = {"padx": 12, "pady": 8}

        head = tk.Frame(self, bg="#eaf3fb")
        head.pack(fill="x")
        tk.Label(head, text="透明挂件制作工具", bg="#eaf3fb", fg="#1a6fb5",
                 font=("Microsoft YaHei", 18, "bold")).pack(pady=(12, 2))
        tk.Label(head, text="把视频的纯色背景（绿幕/蓝幕/纯黑…）抠成透明底，导出带 Alpha 的 MOV 透明视频",
                 bg="#eaf3fb", fg="#555", font=("Microsoft YaHei", 10)).pack()
        tk.Label(head, text="可导出 MOV 透明视频 / 单帧 PNG 透明图 / PNG 序列帧    ·    MP4 不支持透明，故透明视频用 MOV",
                 bg="#eaf3fb", fg="#888", font=("Microsoft YaHei", 8)).pack(pady=(0, 10))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        # 选择视频
        f1 = ttk.LabelFrame(body, text=" 选择视频文件 ")
        f1.pack(fill="x", **pad)
        ttk.Entry(f1, textvariable=self.video_path).pack(side="left", fill="x", expand=True, padx=8, pady=10)
        ttk.Button(f1, text="选择", width=8, command=self.choose_video).pack(side="left", padx=8)
        ttk.Label(f1, textvariable=self.file_size, foreground="#666").pack(anchor="w", padx=8, pady=(0, 6))

        # 抠图设置
        f2 = ttk.LabelFrame(body, text=" 抠图设置 ")
        f2.pack(fill="x", **pad)
        ttk.Label(f2, text="选择要去除的背景色").pack(anchor="w", padx=8, pady=(6, 4))
        row = ttk.Frame(f2); row.pack(padx=8, pady=4)
        self.color_btns = {}
        for name, rgb in PRESET_COLORS.items():
            disp = "#%02x%02x%02x" % (rgb[0], rgb[1], rgb[2])  # rgb 存的是 (R,G,B) 展示色
            btn = tk.Button(row, text=name, width=9, relief="flat", cursor="hand2",
                            bg=disp, fg="#333" if name == "白色" else "white",
                            font=("Microsoft YaHei", 11, "bold"),
                            command=lambda n=name: self.pick_color(n))
            btn.pack(side="left", padx=5, ipady=8)
            self.color_btns[name] = btn
        # 自定义取色 + 自动取色
        tk.Button(row, text="吸管取色", width=9, relief="flat", cursor="hand2",
                  bg="#9e9e9e", fg="white", font=("Microsoft YaHei", 11, "bold"),
                  command=self.pick_from_frame).pack(side="left", padx=5, ipady=8)
        tk.Button(row, text="识别背景", width=9, relief="flat", cursor="hand2",
                  bg="#607d8b", fg="white", font=("Microsoft YaHei", 11, "bold"),
                  command=self.auto_detect).pack(side="left", padx=5, ipady=8)
        self._mark_color()

        r1 = ttk.Frame(f2); r1.pack(fill="x", padx=8, pady=(12, 2))
        ttk.Label(r1, text="容差").pack(side="left")
        ttk.Scale(r1, from_=0, to=1, variable=self.tolerance,
                  command=lambda e: self._on_param()).pack(side="left", fill="x", expand=True, padx=10)
        self.tol_lbl = ttk.Label(r1, width=9, anchor="e", foreground="#1a6fb5"); self.tol_lbl.pack(side="left")

        r2 = ttk.Frame(f2); r2.pack(fill="x", padx=8, pady=2)
        ttk.Label(r2, text="柔和度").pack(side="left")
        ttk.Scale(r2, from_=0, to=0.2, variable=self.softness,
                  command=lambda e: self._on_param()).pack(side="left", fill="x", expand=True, padx=10)
        self.soft_lbl = ttk.Label(r2, width=9, anchor="e", foreground="#1a6fb5"); self.soft_lbl.pack(side="left")

        ttk.Checkbutton(f2, text="去溢色（消除主体边缘的绿边/蓝边）", variable=self.despill,
                        command=self._on_param).pack(anchor="w", padx=8, pady=6)
        self._sync_lbl()

        # 预览
        f3 = ttk.LabelFrame(body, text=" 预览 ")
        f3.pack(fill="both", expand=True, **pad)
        bar = ttk.Frame(f3); bar.pack(fill="x", padx=8, pady=6)
        tk.Button(bar, text="🖼 生成预览图", bg="#4caf50", fg="white", relief="flat",
                  font=("Microsoft YaHei", 11, "bold"), padx=16, pady=4,
                  command=self.gen_preview).pack(side="left")
        tk.Button(bar, text="关闭预览", bg="#9e9e9e", fg="white", relief="flat",
                  font=("Microsoft YaHei", 10), padx=16, pady=4,
                  command=self.close_preview).pack(side="left", padx=8)
        tk.Button(bar, text="💾 导出当前帧 PNG 透明图", bg="#2f7fd0", fg="white", relief="flat",
                  font=("Microsoft YaHei", 10, "bold"), padx=12, pady=4,
                  command=self.export_png).pack(side="left", padx=8)
        ttk.Label(f3, textvariable=self.preview_info, foreground="#4caf50").pack(anchor="w", padx=10)

        # 帧进度
        fr = ttk.Frame(f3); fr.pack(fill="x", padx=8)
        ttk.Label(fr, text="预览帧:").pack(side="left")
        self.slider = ttk.Scale(fr, from_=0, to=0, orient="horizontal",
                                command=lambda e: self._seek(int(float(e))))
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.frame_lbl = ttk.Label(fr, text="0/0"); self.frame_lbl.pack(side="left")

        self.canvas = tk.Canvas(f3, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)

        bgrow = ttk.Frame(f3); bgrow.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(bgrow, text="检查用背景色：").pack(side="left")
        for name, rgb in PREVIEW_BGS.items():
            disp = "#dddddd" if rgb is None else "#%02x%02x%02x" % (rgb[2], rgb[1], rgb[0])
            b = tk.Button(bgrow, text=name, width=6, relief="flat", cursor="hand2",
                          bg=disp, fg="white" if name == "黑" else "#333",
                          command=lambda n=name: self.set_preview_bg(n))
            b.pack(side="left", padx=3)

        # 转换保存
        f4 = ttk.LabelFrame(body, text=" 转换保存 ")
        f4.pack(fill="x", **pad)
        r = ttk.Frame(f4); r.pack(fill="x", padx=8, pady=6)
        tk.Button(r, text="导出 MOV 透明视频", bg="#2f7fd0", fg="white", relief="flat",
                  font=("Microsoft YaHei", 12, "bold"), padx=20, pady=6,
                  command=self.start_convert).pack(side="left")
        tk.Button(r, text="导出 PNG 序列帧", bg="#43a047", fg="white", relief="flat",
                  font=("Microsoft YaHei", 11, "bold"), padx=16, pady=6,
                  command=self.start_export_seq).pack(side="left", padx=8)
        tk.Button(r, text="停止", bg="#e05555", fg="white", relief="flat",
                  font=("Microsoft YaHei", 11), padx=14, pady=6,
                  command=self.stop_convert).pack(side="left", padx=8)
        ttk.Progressbar(r, variable=self.progress, maximum=100).pack(side="left", fill="x", expand=True, padx=10)
        ttk.Label(f4, textvariable=self.status, foreground="#666").pack(anchor="w", padx=10, pady=(0, 8))

    # --------------------------- 参数/选色 ---------------------------
    def _current_key_bgr(self):
        if self.custom_key is not None:
            return self.custom_key
        r, g, b = PRESET_COLORS[self.key_name.get()]
        return (b, g, r)

    def pick_color(self, name):
        self.key_name.set(name)
        self.custom_key = None
        self._mark_color()
        self._refresh_lut(); self._repaint()

    def _mark_color(self):
        for n, b in self.color_btns.items():
            b.config(text=("✓ " + n) if (n == self.key_name.get() and self.custom_key is None) else n)

    def auto_detect(self):
        if self._frame is None:
            self._load_first_frame()
        if self._frame is None:
            messagebox.showwarning("提示", "请先选择视频文件")
            return
        self.custom_key = pick_key_color_from_frame(self._frame)
        self.key_name.set("自定义")
        self._mark_color()
        self._refresh_lut(); self._repaint()
        b, g, r = self.custom_key
        self.status.set(f"已识别背景色 ≈ RGB({r},{g},{b})")

    def pick_from_frame(self):
        """在预览画布上点击取色。"""
        if self._frame is None:
            messagebox.showwarning("提示", "请先生成预览图")
            return
        self.canvas.configure(cursor="crosshair")
        self._picking = True
        self.status.set("请在预览图上点击要抠掉的背景颜色…")
        self.canvas.bind("<Button-1>", self._pick_click, add="+")

    def _pick_click(self, ev):
        if not getattr(self, "_picking", False):
            return
        self._picking = False
        self.canvas.configure(cursor="")
        self.canvas.unbind("<Button-1>")
        # 画布显示尺寸 -> 原帧尺寸
        disp_w = self._tkimg.width() if self._tkimg else 1
        disp_h = self._tkimg.height() if self._tkimg else 1
        h, w = self._frame.shape[:2]
        x = int(ev.x / max(disp_w, 1) * w); y = int(ev.y / max(disp_h, 1) * h)
        x = min(max(x, 0), w - 1); y = min(max(y, 0), h - 1)
        self.custom_key = tuple(int(v) for v in self._frame[y, x])
        self.key_name.set("自定义")
        self._mark_color()
        self._refresh_lut(); self._repaint()
        b, g, r = self.custom_key
        self.status.set(f"取色 RGB({r},{g},{b}) 为背景色，正在抠除")

    def _sync_lbl(self):
        self.tol_lbl.config(text=f"{self.tolerance.get():.4f}")
        self.soft_lbl.config(text=f"{self.softness.get():.4f}")

    def _on_param(self):
        self._sync_lbl()
        self._refresh_lut()
        if self._frame is not None:
            self._bgra = key_frame(self._frame, *self._lut)
            self._repaint()

    def _refresh_lut(self):
        self._lut = build_key_lut(self._current_key_bgr(),
                                  self.tolerance.get(), self.softness.get(),
                                  self.despill.get())

    def set_preview_bg(self, name):
        self.preview_bg.set(name)
        self._repaint()

    # --------------------------- 选视频 ---------------------------
    def choose_video(self):
        p = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", " ".join("*" + e for e in VIDEO_EXTS)), ("所有文件", "*.*")])
        if p:
            self.open_video(p)

    def open_video(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法读取该视频，请确认文件未损坏且编码受支持。")
            return
        if self._cap:
            self._cap.release()
        self._cap = cap
        self.video_path.set(path)
        self.file_size.set("文件大小：" + human_size(os.path.getsize(path)))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self.slider.configure(to=max(self.total_frames - 1, 0))
        self.cur_frame_idx.set(0)
        self._load_first_frame()

    def _load_first_frame(self):
        if not self._cap:
            return
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, self.cur_frame_idx.get())
        ok, frame = self._cap.read()
        if ok:
            self._frame = frame
            self._bgra = key_frame(frame, *self._lut)
            self.preview_info.set(f"✅ 预览帧 {self.cur_frame_idx.get()+1}/{self.total_frames}  "
                                  f"({frame.shape[1]}×{frame.shape[0]})")
            self._repaint()

    def _seek(self, idx):
        if not self._cap or self.total_frames <= 0:
            return
        idx = min(max(idx, 0), self.total_frames - 1)
        self.cur_frame_idx.set(idx)
        self._load_first_frame()
        self.frame_lbl.config(text=f"{idx+1}/{self.total_frames}")

    # --------------------------- 预览绘制 ---------------------------
    def _repaint(self):
        if self._bgra is None:
            return
        bg = PREVIEW_BGS[self.preview_bg.get()]
        img = composite(self._bgra, bg)
        self.canvas.update_idletasks()
        cw, ch = self.canvas.winfo_width() - 10, self.canvas.winfo_height() - 10
        h, w = img.shape[:2]
        if cw > 10 and ch > 10:
            scale = min(cw / w, ch / h, 1.0)
            if scale < 1:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._tkimg = tk.PhotoImage(data=self._to_png(img))
        self.canvas.delete("all")
        self.canvas.create_image(5, 5, anchor="nw", image=self._tkimg)

    def gen_preview(self):
        if self.video_path.get() and not self._cap:
            self.open_video(self.video_path.get())
        if self._frame is None:
            messagebox.showwarning("提示", "请先选择视频文件")
            return
        self._refresh_lut()
        self._bgra = key_frame(self._frame, *self._lut)
        self._repaint()

    def close_preview(self):
        self._bgra = None
        self.canvas.delete("all")
        self.preview_info.set("")

    @staticmethod
    def _to_png(rgb):
        h, w, _ = rgb.shape
        raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(raw, 6))
        png += chunk(b"IEND", b"")
        return base64.b64encode(png)

    # --------------------------- 导出 PNG ---------------------------
    def export_png(self):
        if self._bgra is None:
            self.gen_preview()
        if self._bgra is None:
            messagebox.showwarning("提示", "请先生成预览图")
            return
        out = filedialog.asksaveasfilename(title="保存 PNG 透明图", defaultextension=".png",
                                           filetypes=[("PNG 透明图", "*.png")])
        if not out:
            return
        cv2.imwrite(out, self._bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        self.status.set(f"✅ 已导出 PNG 透明图：{out}（{human_size(os.path.getsize(out))}）")

    # --------------------------- 导出视频/序列 ---------------------------
    def stop_convert(self):
        self._stop.set()

    def start_convert(self):
        self._run_export("mov")

    def start_export_seq(self):
        self._run_export("png")

    def _run_export(self, mode):
        path = self.video_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("提示", "请先选择视频文件")
            return
        if mode == "mov" and not find_ffmpeg():
            messagebox.showerror("缺少 ffmpeg",
                                 "未找到 ffmpeg，无法导出透明 MOV。\n"
                                 "Windows：下载 ffmpeg.exe 放到本程序同目录或加入 PATH\n"
                                 "macOS：brew install ffmpeg")
            return
        if mode == "mov":
            out = filedialog.asksaveasfilename(title="保存透明 MOV", defaultextension=".mov",
                                               filetypes=[("QuickTime MOV (透明)", "*.mov")])
        else:
            out = filedialog.askdirectory(title="选择 PNG 序列帧保存文件夹")
        if not out:
            return
        self._refresh_lut()
        lut = self._lut
        self._stop.clear(); self.progress.set(0)
        threading.Thread(target=self._worker, args=(path, out, mode, lut), daemon=True).start()

    def _worker(self, src, out, mode, lut):
        try:
            self._q.put(("status", "逐帧抠图中…"))
            cap = cv2.VideoCapture(src)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if mode == "mov":
                tmpdir = tempfile.mkdtemp(prefix="tvk_")
                pattern = os.path.join(tmpdir, "f_%06d.png")
            else:
                os.makedirs(out, exist_ok=True)
                pattern = os.path.join(out, "frame_%06d.png")
            i = 0
            while True:
                if self._stop.is_set():
                    self._q.put(("status", "已停止")); return
                ok, frame = cap.read()
                if not ok:
                    break
                bgra = key_frame(frame, *lut)
                cv2.imwrite(pattern % i, bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                i += 1
                if total:
                    self._q.put(("progress", i / total * 80))
                    self._q.put(("status", f"抠图中 {i}/{total}"))
            cap.release()
            if mode == "mov":
                self._q.put(("status", "编码透明 MOV 中…（ffmpeg）"))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
                encode_mov(pattern, out, fps, w, h)
                shutil.rmtree(tmpdir, ignore_errors=True)
                self._q.put(("status", f"✅ 完成！透明 MOV 已保存：{out}（{human_size(os.path.getsize(out))}）"))
            else:
                self._q.put(("status", f"✅ 完成！{i} 张 PNG 透明序列帧已保存到：{out}"))
            self._q.put(("progress", 100))
        except Exception:
            self._q.put(("status", "出错"))
            self._q.put(("error", traceback.format_exc(limit=2)))

    def _poll(self):
        try:
            while True:
                kind, val = self._q.get_nowait()
                if kind == "progress":
                    self.progress.set(val)
                elif kind == "status":
                    self.status.set(val)
                elif kind == "error":
                    messagebox.showerror("错误", val)
        except queue.Empty:
            pass
        self.after(80, self._poll)


if __name__ == "__main__":
    App().mainloop()
