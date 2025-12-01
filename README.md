
YOLOV8模型训练工地安全行为头盔背心检测数据集 工地施工安全行为监测数据集 工地安全帽头盔反光衣检测数据集的训练及应用 智慧工地安全行为模型
@[toc]
---

### 🛠️ 施工安全检测数据集（Construction Safety Detection Dataset）信息表

| **项目** | **详细信息** |
|---------|-------------|
| **数据集名称** | 施工安全数据集（Construction Safety Dataset） |
| **任务类型** | 目标检测（Object Detection） |
| **图像总数** | 1206 张 |
| **数据划分** | - 训练集（train）：997 张<br>- 验证集（val）：119 张<br>- 测试集（test）：90 张 |
| **图像尺寸** | 多样（常见为 1920×1080 或 1280×720），已缩放适配YOLO训练 |
| **标注格式** | YOLO 格式 `.txt` 文件（每图对应一个文本文件，内容：`class_id x_center y_center width height`，归一化坐标） |
| **类别数量（nc）** | 5 类 |
| **类别名称（names）** | `helmet`（头盔）<br>`no-helmet`（无头盔）<br>`no-vest`（无背心）<br>`person`（人）<br>`vest`（背心） |
| **标签说明** | - `person`：所有人员（无论是否穿戴）<br>- `helmet` / `no-helmet`：戴头盔与未戴头盔的人员<br>- `vest` / `no-vest`：穿反光背心与未穿背心的人员<br>✅ 支持多标签联合判断（如一人可同时有 `person` + `no-helmet` + `no-vest`） |
| **适用模型** | YOLOv5 / YOLOv8 / YOLOv10 / YOLOv11 等全系列YOLO架构 |
| **是否可直接训练** | ✅ 是，提供完整 train/val/test 划分和 YOLO 标注文件，开箱即用 |
| **数据来源** | 实际工地监控视频抽帧 + 公开数据增强，涵盖白天、夜晚、雨雾等复杂场景 |
| **应用场景** | 工地安全监管、AI视频巡检、智能安防系统、无人值守监控 |

---

### 📁 推荐数据组织结构

```bash
construction_safety_dataset/
├── images/
│   ├── train/      # 997 张
│   ├── val/        # 119 张
│   └── test/       # 90 张
├── labels/
│   ├── train/      # 对应 .txt 标签文件
│   ├── val/
│   └── test/
├── data.yaml       # YOLO训练配置文件
└── README.md
```

---

### 🧾 `data.yaml` 配置文件示例

```yaml
# data.yaml
train: ./construction_safety_dataset/images/train
val: ./construction_safety_dataset/images/val
test: ./construction_safety_dataset/images/test

# 类别数量
nc: 5

# 类别名称（按ID顺序）
names:
  - helmet     # 戴头盔
  - no-helmet  # 未戴头盔
  - no-vest    # 未穿背心
  - person     # 人员（通用）
  - vest       # 穿反光背心
```

---

### 🎯 主要应用方向

| 应用场景 | 功能实现 |
|--------|----------|
| **智能工地监控** | 自动识别未佩戴安全头盔、未穿反光背心等违规行为，实时报警 |
| **AI视频分析平台** | 接入摄像头流，实现24小时无人值守安全巡检 |
| **安全管理报告生成** | 统计违规次数、高频区域，辅助安全培训与制度优化 |
| **无人机巡检** | 搭载AI模型的无人机自动飞行并检测高空作业安全状况 |
| **教学与科研** | 用于计算机视觉课程设计、目标检测算法改进研究 |

---

### ✅ 数据集优势总结

| 优势 | 说明 |
|------|------|
| ✅ **真实场景覆盖** | 包含遮挡、光照变化、多人重叠等复杂工地环境 |
| ✅ **精准标注** | 所有目标均人工精标，边界框紧贴人体及防护装备 |
| ✅ **多标签设计** | 同时标注“人”、“头盔”、“背心”状态，支持细粒度分析 |
| ✅ **开箱即用** | 提供完整划分与YOLO格式标签，无需预处理即可训练 |
| ✅ **高实用价值** | 可直接部署于智慧工地、园区安防等实际系统中 |

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/83c20f207b484c2590e07a6a73bf4316.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/406ee134863a421281b41efa3f6b2b59.png)
使用 YOLOv8 训练这个施工安全检测数据集的详细步骤。你已经提供了清晰的数据信息，接下来将涵盖从环境配置到训练、推理和评估的完整流程。代码示例，仅供参考学习使用。

---

### ✅ 一、环境准备（CUDA + Anaconda + 虚拟环境 + 依赖安装）

#### 1. 检查 CUDA 驱动
确保你的 GPU 支持 CUDA，并已安装对应驱动：
```bash
nvidia-smi
```
输出应显示驱动版本和 GPU 状态。

#### 2. 安装 Anaconda
前往官网下载并安装：https://www.anaconda.com/products/distribution

#### 3. 创建 Python 虚拟环境
```bash
conda create -n safety_detection python=3.9
conda activate safety_detection
```

#### 4. 安装必要依赖
```bash
# PyTorch (根据你的CUDA版本选择，这里是cu118)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# YOLOv8 (Ultralytics)
pip install ultralytics

# 其他常用库
pip install opencv-python matplotlib pandas seaborn
```

> 💡 验证安装成功：
> ```python
> import torch
> print(torch.cuda.is_available())  # 应输出 True
> ```

---

### ✅ 二、数据集结构与 `data.yaml` 配置

#### 数据目录结构要求如下：
```
safety_dataset/
├── images/
│   ├── train/        # 997 张
│   ├── val/          # 119 张
│   └── test/         # 90 张
├── labels/
│   ├── train/        # 对应 txt 标注文件
│   ├── val/
│   └── test/
└── data.yaml         # 数据集配置文件
```

#### 创建 `data.yaml` 文件（放在项目根目录）
```yaml
# data.yaml
train: ./safety_dataset/images/train
val: ./safety_dataset/images/val
test: ./safety_dataset/images/test

# 类别数量
nc: 5

# 类别名称（必须与标签索引一致）
names: ['helmet', 'no-helmet', 'no-vest', 'person', 'vest']
```

> ⚠️ 注意：YOLO 的标签 `.txt` 文件中类别索引为 0~4，分别对应上述名字。

---

### ✅ 三、模型训练代码（使用 YOLOv8 官方预训练模型）

```python
from ultralytics import YOLO
import os

# 设置路径
DATA_YAML = "safety_dataset/data.yaml"
PROJECT_DIR = "runs/safety_helmet_vest"

# 加载预训练模型（推荐使用 yolov8m 或 yolov8l 提升精度）
model = YOLO('yolov8m.pt')  # 可选: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x

# 开始训练
results = model.train(
    data=DATA_YAML,
    epochs=100,           # 可根据 loss 曲线调整
    imgsz=640,            # 输入图像大小
    batch=16,             # 根据显存调整（16适合12GB显卡）
    name='yolov8m_safety',
    project=PROJECT_DIR,
    device=0 if torch.cuda.is_available() else 'cpu',  # 使用GPU
    workers=4,            # 数据加载线程数
    optimizer='AdamW',    # 更稳定的优化器
    lr0=0.001,            # 初始学习率
    patience=10,          # 早停：验证loss连续10轮不下降则停止
    save_period=5,        # 每5轮保存一次模型
    exist_ok=True
)

print("✅ 训练完成！")
```

> 📁 模型和日志将保存在 `runs/safety_helmet_vest/yolov8m_safety/` 目录下。

---

### ✅ 四、推理代码（单张图 / 视频 / 文件夹）

#### 1. 加载训练好的模型进行预测
```python
from ultralytics import YOLO
import cv2

# 加载最佳权重
model = YOLO('runs/safety_helmet_vest/yolov8m_safety/weights/best.pt')

# 单张图像检测
results = model.predict(
    source='test_image.jpg',      # 可是路径、URL、ndarray
    conf=0.25,                    # 置信度阈值
    iou=0.45,                     # NMS IOU 阈值
    show=False,                   # 是否弹窗显示
    save=True,                    # 保存结果图
    project='inference_results',
    name='output'
)

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
    cv2.imshow('Result', im)
    cv2.waitKey(0)
cv2.destroyAllWindows()
```

#### 2. 批量推理整个文件夹
```python
results = model.predict(
    source='safety_dataset/images/test/',
    save=True,
    project='inference_results',
    name='batch_test'
)
```

#### 3. 视频流检测（摄像头或视频文件）
```python
results = model.predict(
    source=0,           # 0 表示摄像头；也可传入视频路径
    show=True,          # 实时显示
    conf=0.3
)
```

---

### ✅ 五、模型评估代码（在测试集上评估）

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/safety_helmet_vest/yolov8m_safety/weights/best.pt')

# 在测试集上评估
metrics = model.val(
    data='safety_dataset/data.yaml',
    split='test',       # 使用 test 集
    batch=16,
    imgsz=640,
    device=0 if torch.cuda.is_available() else 'cpu',
    project='val_results',
    name='test_evaluation'
)

# 输出关键指标
print(f"mAP@0.5: {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.precision:.4f}")
print(f"Recall: {metrics.box.recall:.4f}")

# 每类的 AP
for i, name in enumerate(metrics.names):
    print(f"AP@0.5 for {name}: {metrics.box.maps[i]:.4f}")
```

---

### ✅ 六、可视化训练结果（可选）

训练完成后，`runs/safety_helmet_vest/yolov8m_safety/` 目录会生成以下图表：

- `results.png`：训练损失、mAP、precision、recall 曲线
- `confusion_matrix.png`：混淆矩阵
- `PR_curve.png`：各类别的 Precision-Recall 曲线

你可以用 `matplotlib` 手动加载查看：
```python
from PIL import Image
Image.open("runs/safety_helmet_vest/yolov8m_safety/results.png").show()
```

---

### ✅ 七、模型导出（用于部署）

```python
# 导出为 ONNX（通用格式，可用于 C++, Python, TensorRT）
model.export(format='onnx', dynamic=True, opset=13)

# 导出为 TensorRT（高性能部署）
# model.export(format='engine', device=0)

# 导出为 TorchScript
model.export(format='torchscript')
```




