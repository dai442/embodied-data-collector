# Embodied Data Collector

具身智能本地数据采集与质检工具，支持键盘/手柄遥操作、人脸表情联动、虚拟机械臂+虚拟脸可视化、HDF5 存储、自动质检、LeRobot v2 导出。

## 功能
- 摄像头 + 7 维人脸表情特征
- 键盘 WASD / Xbox 手柄遥操作
- 虚拟机械臂 + 虚拟蓝色圆脸联动
- 切分 Episode 保存 HDF5
- 丢帧/抖动/越界质检 + JSON 报告
- LeRobot v2 导出

## 运行
```bash
pip install -r requirements.txt
python collect_app.py