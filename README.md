# CNN Image Classification (MNIST & CIFAR-10)

**卷积神经网络图像分类实验 | CNN Practice with MNIST and CIFAR-10**

基于 PyTorch 的 CNN 图像分类实验：MNIST 手写数字识别（JPG 格式）与 CIFAR-10 物体分类，包含轻量/深层两种网络架构对比、超参数消融实验与自定义手写数字识别。

PyTorch CNN experiments on MNIST (JPG format) and CIFAR-10: lightweight vs deep architectures, hyperparameter sweeps, and custom handwritten-digit recognition.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

---

## 功能 | Features

- **MNIST 训练**（`mnist.py`）：JPG 数据集 → 灰度化 → 3 层 CNN，基础手写数字识别
- **架构对比**（`path.py`）：轻量浅层（2 层卷积） vs 深层大容量（3 层卷积）模型，输出训练损失与测试准确率对比曲线
- **CIFAR-10 训练**（`cifar10.py`）：读取 CIFAR-10 官方 pickle 数据，3 通道 CNN 分类
- **自定义识别**（`predict_digit.py`）：OpenCV 预处理（二值化/裁剪/缩放 28×28）+ 模型推理
- **超参数消融**：`experiments/` 中收录了三层结构下不同 hidden 维度/学习率/训练轮数的准确率曲线

## 快速开始 | Quick Start

```bash
pip install -r requirements.txt
```

### 数据准备

- **MNIST JPG**：下载 MNIST JPG 数据集后放入 `data/MNIST Dataset JPG format/MNIST Dataset JPG format/`（含 `MNIST - JPG - training` / `MNIST - JPG - testing` 目录），或用 torchvision 的 `MNIST` 接口生成
- **CIFAR-10**：将官方 Python 版本解压至 `data/cifar-10-python/cifar-10-batches-py/`，或运行 `cifar10.py` 前用 `torchvision.datasets.CIFAR10` 下载

### 运行

```bash
python mnist.py          # MNIST 基础训练
python path.py           # 模型A/B 架构对比训练
python cifar10.py        # CIFAR-10 训练
python predict_digit.py  # 自定义手写数字识别（需先训练并得到 模型B_深层大容量.pth）
```

## 项目结构 | Project Structure

```
├── mnist.py              # MNIST JPG 训练
├── path.py               # 轻量 vs 深层 CNN 对比
├── cifar10.py            # CIFAR-10 训练
├── predict_digit.py      # 自定义手写数字识别
├── experiments/          # 实验产物（准确率曲线等）
│   ├── model_comparison_curves.png      # 模型A/B 训练曲线对比
│   ├── 2layer_acc*.png                  # 两层结构实验
│   ├── 3layer_h*_lr*_ep*_acc*.png       # 三层结构超参数消融（文件名含配置与准确率）
│   └── 4layer_acc75.78.png              # 四层结构实验
└── requirements.txt
```

## 实验结果摘要 | Experiment Summary

三层卷积网络（hidden=128, lr=0.001, 25 epochs）在 MNIST 测试集上达到约 **76.7%** 准确率；深层大容量模型（3 层卷积）优于轻量浅层模型（2 层卷积）。更多超参数组合见 `experiments/`。

> 注：模型权重（`.pth`）体积较大未入库，需自行训练获得。

## 开源协议 | License

本项目基于 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE) 发布。
