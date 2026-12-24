# -*- coding: utf-8 -*-
"""
一键打包脚本：把 TransparentVideoMaker.py 打包成免安装的 .exe（Windows）
用法：在本文件夹打开命令行，执行  python build_exe.py
它会自动：装依赖 -> 调用 PyInstaller 打包 -> 提示把 ffmpeg.exe 放到 exe 同目录
"""
import sys, os, subprocess, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "TransparentVideoMaker.py")

print("[1/3] 安装依赖 opencv / numpy / pyinstaller ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-U",
                "opencv-python", "numpy", "pyinstaller"], check=True)

print("[2/3] 开始打包 exe（约 1~3 分钟，请耐心等待）...")
subprocess.run([sys.executable, "-m", "PyInstaller",
                "-F", "-w", "--clean",
                "--name", "透明挂件制作工具",
                MAIN], check=True, cwd=HERE)

exe = os.path.join(HERE, "dist", "透明挂件制作工具.exe")
print("[3/3] 打包完成！")
print("  exe 位置：", exe)
if shutil.which("ffmpeg"):
    print("  已检测到系统 ffmpeg，exe 可直接导出 MOV 透明视频。")
else:
    print("  ⚠ 导出 MOV 透明视频需要 ffmpeg：")
    print("    从 https://www.gyan.dev/ffmpeg/builds/ 下载，解压后把 bin\\ffmpeg.exe")
    print("    复制到 exe 同目录即可（PNG 透明图/序列帧不需要它）。")
print("\n把 exe（连同 ffmpeg.exe）发给别人，双击即可使用，无需装 Python。")
