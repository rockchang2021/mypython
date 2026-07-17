import ultralytics
from ultralytics import YOLO
import numpy
import cv2
import PySide6

print(f'ultralytics 版本: {ultralytics.__version__}')
print(f'numpy 版本: {numpy.__version__}')
print(f'opencv 版本: {cv2.__version__}')
print(f'PySide6 版本: {PySide6.__version__}')

# 测试YOLO模块加载
model = YOLO('yolo11n.pt')
print(f'YOLO模型默认名称: {model.model_name}')
print('✅ 环境全部导入正常！')