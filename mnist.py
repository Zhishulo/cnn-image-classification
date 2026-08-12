import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import os
import torch.nn as nn
#超参数
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCH = 30


# 1. 定义路径（相对于项目根目录，请先下载 MNIST JPG 数据集到 data/ 下）
# 注意：字符串前面的 r 表示“原始字符串”，防止反斜杠转义
DATA_DIR = os.path.join('data', 'MNIST Dataset JPG format', 'MNIST Dataset JPG format')
train_dir = os.path.join(DATA_DIR, 'MNIST - JPG - training')
test_dir = os.path.join(DATA_DIR, 'MNIST - JPG - testing')

# 2. 数据预处理（这里有个超级大陷阱！）
# JPG图片默认是彩色3通道（RGB），但你的CNN第一层要接受1通道（灰度）。
# 所以我们必须加一句 transforms.Grayscale() 把彩图变成黑白！
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 关键！把3通道变成1通道
    transforms.ToTensor(),                         # 变成张量 (0~1)
    transforms.Normalize((0.5,), (0.5,))          # 标准化到 [-1, 1] 区间
])

# 3. 加载数据集（ImageFolder 会根据子文件夹名字自动打标签）
train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform)

# 4. 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 5. 查看一下读进来的数据形状
sample_data, sample_label = next(iter(train_loader))


class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()

        # 第一层卷积：输入1通道（灰度），输出32通道，3x3卷积核，边缘补1圈0
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()  # 激活函数，把负数变成0
        self.pool1 = nn.MaxPool2d(2)  # 池化层，缩小一半（28x28 变成 14x14）
