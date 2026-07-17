# PyTorch 图像分类学习项目

基于 [PyTorch 60分钟入门教程](https://docs.pytorch.ac.cn/tutorials/beginner/deep_learning_60min_blitz.html) 的渐进式学习项目，从 Tensor 基础到 CNN 训练，最终实现对 CIFAR10 图像数据集的分类。

## 环境要求

- Python 3.12+
- CUDA 12.6（GPU 加速，可选）
- PyTorch 2.13.0

## 快速开始

### 1. 创建并激活虚拟环境

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. 安装依赖

**GPU 版本（CUDA 12.6）：**

```bash
pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu126
```

**CPU 版本：**

```bash
pip install -r requirements.txt
```

> `requirements.txt` 中锁定的是 CUDA 12.6 版本的 torch，CPU 用户请使用官方默认源安装。

### 3. 运行脚本

按学习顺序依次运行：

```bash
# 第1步：了解 Tensor 基础
python ImageClassification/torch_tensor.py

# 第2步：了解 Autograd 自动求导
python ImageClassification/torch_utograd.py

# 第3步：了解神经网络定义
python ImageClassification/neural_net.py

# 第4步：CIFAR10 数据加载与 CNN 训练/评估（主脚本）
python ImageClassification/ImageClassification.py

# 第5步：ResNet18 迁移学习
python ImageClassification/ConvolutionalNeuralNetworks.py
```

## 项目结构

```
PyTorch/
├── ImageClassification/               # 所有源码
│   ├── torch_tensor.py                 # Tensor 基础操作与 GPU 迁移
│   ├── torch_utograd.py                # Autograd 自动求导机制
│   ├── neural_net.py                   # 神经网络定义与前向传播演示
│   ├── ImageClassification.py          # 主脚本：CIFAR10 CNN 训练与评估
│   ├── ConvolutionalNeuralNetworks.py  # ResNet18 迁移学习微调
│   └── imgshow.py                      # 图像可视化工具函数
├── data/                               # CIFAR10 数据集（自动下载）
├── cifar_net.pt                        # 训练保存的模型权重
├── requirements.txt                    # 项目依赖
├── CLAUDE.md                           # Claude Code 指导文件
└── venv/                               # Python 虚拟环境
```

## 学习内容概览

### Tensor 基础 (`torch_tensor.py`)

张量的创建、运算、NumPy 互操作，以及 GPU 加速：

```python
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
tensor = tensor.to(device)
```

### Autograd (`torch_utograd.py`)

自动求导机制——`requires_grad` 追踪梯度、`grad_fn` 计算图回溯、`backward()` 反向传播。

### 神经网络 (`neural_net.py`)

继承 `nn.Module` 定义 LeNet 风格 CNN（1通道输入版），使用 `MSELoss` 演示损失计算和梯度回传。

### CIFAR10 分类 (`ImageClassification.py`)

**核心脚本**，包含完整流程：

- 使用 `torchvision.transforms.v2` 新版 API 预处理数据
- 定义 3 通道输入的 CNN（`Conv2d → MaxPool → Linear`）
- SGD 优化器 + `CrossEntropyLoss` 训练
- 加载模型权重并逐类评估精度

网络结构：

```
Conv2d(3, 6, 5) → ReLU → MaxPool(2×2)
Conv2d(6, 16, 5) → ReLU → MaxPool(2×2)
Flatten → Linear(400, 120) → ReLU
Linear(120, 84) → ReLU
Linear(84, 10)
```

### 迁移学习 (`ConvolutionalNeuralNetworks.py`)

基于 ResNet18 的微调——冻结预训练参数，替换最后的全连接层为 10 分类输出：

```python
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(512, 10)
```

## CIFAR10 类别

| 编号 | 类别 |
|:---:|:---:|
| 0 | airplane |
| 1 | automobile |
| 2 | bird |
| 3 | cat |
| 4 | deer |
| 5 | dog |
| 6 | frog |
| 7 | horse |
| 8 | ship |
| 9 | truck |
