import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
# ========== 配置超参数 ==========
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10

DATA_DIR = os.path.join("data", "cifar-10-python", "cifar-10-batches-py")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# CIFAR-10 对应 10 个类别
CLASS_NAMES = ['飞机', '汽车', '鸟', '猫', '鹿',
               '狗', '青蛙', '马', '船', '卡车']


# ========== 1. 读取本地 batch 文件 ==========
def load_cifar_batch(file_path):
    """读取单个 batch 文件"""
    with open(file_path, 'rb') as f:
        # CIFAR 官方 pickle 文件需用 latin1 编码读取
        batch = pickle.load(f, encoding='latin1')
    # data 原始形状 (10000, 3072) → 3通道 × 32宽 × 32高 = 3072
    data = batch['data'].reshape(-1, 3, 32, 32).astype(np.float32)
    labels = np.array(batch['labels'], dtype=np.int64)
    return data, labels


# 合并 5 个训练 batch
train_data_list = []
train_labels_list = []
for i in range(1, 6):
    file_path = os.path.join(DATA_DIR, f"data_batch_{i}")
    # 调试用：打印一下实际读取的路径，确认对不对
    print(f"正在读取: {file_path}")
    data, labels = load_cifar_batch(file_path)
    train_data_list.append(data)
    train_labels_list.append(labels)

train_data = np.concatenate(train_data_list, axis=0)
train_labels = np.concatenate(train_labels_list, axis=0)

# 加载测试 batch
test_file_path = os.path.join(DATA_DIR, "test_batch")
test_data, test_labels = load_cifar_batch(test_file_path)

print(f"训练集: {train_data.shape[0]} 张图像")
print(f"测试集: {test_data.shape[0]} 张图像")

# ========== 2. 数据归一化 + 封装 Dataset ==========
# CIFAR-10 通用均值和标准差（RGB 三通道）
MEAN = np.array([0.4914, 0.4822, 0.4465]).reshape(3, 1, 1)
STD = np.array([0.2023, 0.1994, 0.2010]).reshape(3, 1, 1)

# 像素值从 [0, 255] 缩到 [0, 1]，再做标准化
train_data = (train_data / 255.0 - MEAN) / STD
test_data = (test_data / 255.0 - MEAN) / STD


class CifarDataset(Dataset):
    def __init__(self, data, labels):
        # 关键：加上 .float() 强制转成 float32，和模型类型对齐
        self.data = torch.from_numpy(data).float()
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


train_dataset = CifarDataset(train_data, train_labels)
test_dataset = CifarDataset(test_data, test_labels)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# ========== 3. 搭建 CNN 模型 ==========
class CifarCNN(nn.Module):
    def __init__(self):
        super(CifarCNN, self).__init__()
        # 第 1 组：卷积 + ReLU + 最大池化
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)  # 尺寸：32×32 → 16×16

        # 第 2 组：卷积 + ReLU + 最大池化
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)  # 尺寸：16×16 → 8×8


        # 全连接分类头
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)  # 随机失活，缓解过拟合
        self.fc2 = nn.Linear(128, 10)  # 输出 10 个类别的概率

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))

        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


model = CifarCNN().to(DEVICE)

# ========== 4. 损失函数 + 优化器 ==========
criterion = nn.CrossEntropyLoss()  # 分类任务标准交叉熵损失
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ========== 5. 训练循环 ==========
train_loss_history = []
test_acc_history = []
# patience = 8       # 连续8轮不提升就停止
# best_acc = 0.0     # 记录最优准确率
# stop_count = 0     # 不提升计数

for epoch in range(EPOCHS):
    model.train()  # 切换训练模式
    total_loss = 0

    for data, target in train_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        optimizer.zero_grad()  # 清空上一批梯度
        output = model(data)  # 前向传播
        loss = criterion(output, target)  # 计算损失
        loss.backward()  # 反向传播，算梯度
        optimizer.step()  # 更新权重参数

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_loss_history.append(avg_loss)

    # ========== 6. 测试集评估 ==========
    model.eval()  # 切换评估模式
    correct = 0
    total = 0

    with torch.no_grad():  # 关闭梯度计算，省显存、提速度
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            _, predicted = torch.max(output.data, 1)  # 取概率最大的类别
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = 100 * correct / total
    test_acc_history.append(accuracy)
    #
    # # ============ 早停逻辑 ============
    # if accuracy > best_acc:
    #     best_acc = accuracy
    #     stop_count = 0
    #     torch.save(model.state_dict(), "best_cifar_cnn.pth")
    #     print(f"刷新最高准确率: {best_acc:.2f}%，已保存最优模型")
    # else:
    #     stop_count += 1
    #     print(f"⏸ 准确率未提升，累计等待轮数: {stop_count}/{patience}")
    #     if stop_count >= patience:
    #         print(f"\n连续{patience}轮无提升，触发早停，自动结束训练！")
    #         break
    # ========================
    print(f"Epoch {epoch + 1:2d}/{EPOCHS} | 训练损失: {avg_loss:.4f} | 测试准确率: {accuracy:.2f}%")

# ========== 7. 可视化训练过程 ==========

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
# 用真实训练轮数
plt.plot(range(1, len(train_loss_history)+1), train_loss_history, 'b-o', markersize=4)
plt.xlabel('训练轮数 Epoch')
plt.ylabel('损失 Loss')
plt.title('训练损失变化曲线')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(1, len(test_acc_history)+1), test_acc_history, 'r-o', markersize=4)
plt.xlabel('训练轮数 Epoch')
plt.ylabel('准确率 Accuracy (%)')
plt.title('测试集准确率变化')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\n训练完成！最终测试准确率: {test_acc_history[-1]:.2f}%")
torch.save(model, "128，0.001，20.pth")
print("完整模型保存成功")
