import os
import ultralytics

# 打印ultralytics安装根目录
pkg_path = os.path.dirname(ultralytics.__file__)
print(f"Ultralytics 源码根目录：{pkg_path}\n")

# 关键文件路径
head_file = os.path.join(pkg_path, "nn/modules/head.py")
cfg_dir = os.path.join(pkg_path, "cfg/models")

# 1. 检查检测头文件
if os.path.exists(head_file):
    with open(head_file, "r", encoding="utf-8") as f:
        content = f.read()
    has_Detect = "class Detect(" in content
    has_DetectFreeNMS = "class DetectFreeNMS(" in content
    print("【检测头支持情况】")
    print(f"✅ Detect(YOLOv8/YOLO11): {has_Detect}")
    print(f"✅ DetectFreeNMS(YOLO26): {has_DetectFreeNMS}\n")
else:
    print("❌ 找不到 head.py\n")

# 2. 检查模型yaml配置文件夹
print("【内置模型架构yaml】")
for name in ["yolov8", "yolo11", "yolo26"]:
    folder = os.path.join(cfg_dir, name)
    exist = os.path.isdir(folder)
    print(f"  {name}: {'✅ 存在' if exist else '❌ 不存在'}")