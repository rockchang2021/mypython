from ultralytics import YOLO
from ultralytics import __version__
print("YOLO版本：", __version__)
# 首次运行自动下载 yolo11n-pose.pt 轻量姿态模型
#model1 = YOLO("yolo11n-pose.pt")
# 自动下载yolo11s.pt
#model2 = YOLO("yolo11s.pt")
# 分割
#model3 = YOLO("yolo11s-seg.pt")
# 姿态
#model4 = YOLO("yolo11s-pose.pt")
# 旋转框
#model5 = YOLO("yolo11s-obb.pt")
# 分类
model6 = YOLO("yolo11s-cls.pt")
# 高分辨率P6
#model7 = YOLO("yolo11x-p6.pt")
print("模型加载成功，环境OK")