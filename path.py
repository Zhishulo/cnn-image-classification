import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 中文显示配置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ========== 1. 基础配置与数据集路径 ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.join("data", "MNIST Dataset JPG format", "MNIST Dataset JPG format")
TRAIN_DIR = os.path.join(DATA_DIR, "MNIST - JPG - training")
TEST_DIR  = os.path.join(DATA_DIR, "MNIST - JPG - testing")
BATCH_SIZE = 64
EPOCHS = 15
LR = 0.001

# ========== 2. 数据预处理与加载 ==========
transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
test_dataset  = datasets.ImageFolder(TEST_DIR,  transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)
print(f"训练集：{len(train_dataset)}张，测试集：{len(test_dataset)}张")

# ========== 3. 定义两种不同的CNN模型 ==========
# 模型A：轻量浅层网络（2层卷积）
class CNN_A(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 模型B：深层大容量网络（3层卷积，更多通道）
class CNN_B(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)  # 5×5大卷积核
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.pool3(self.relu(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ========== 4. 训练与测试函数 ==========
def train_model(model, name):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    train_loss_log, test_acc_log = [], []

    print(f"\n===== 开始训练 {name} =====")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += output.argmax(1).eq(target).sum().item()
            total += target.size(0)

        # 测试
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                output = model(data)
                test_correct += output.argmax(1).eq(target).sum().item()
                test_total += target.size(0)

        avg_loss = total_loss / len(train_loader)
        test_acc = 100. * test_correct / test_total
        train_loss_log.append(avg_loss)
        test_acc_log.append(test_acc)
        print(f"Epoch {epoch:2d} | 训练损失: {avg_loss:.4f} | 测试准确率: {test_acc:.2f}%")

    # 保存模型
    torch.save(model.state_dict(), f"{name}.pth")
    print(f"{name} 训练完成，已保存为 {name}.pth")
    return train_loss_log, test_acc_log

# ========== 5. 分别训练两个模型 ==========
model_a = CNN_A().to(DEVICE)
loss_a, acc_a = train_model(model_a, "模型A_轻量浅层")

model_b = CNN_B().to(DEVICE)
loss_b, acc_b = train_model(model_b, "模型B_深层大容量")

# ========== 6. 绘制对比可视化曲线 ==========
epochs = range(1, EPOCHS+1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 左图：训练损失对比
ax1.plot(epochs, loss_a, 'b-o', label='模型A（2层卷积）', markersize=4)
ax1.plot(epochs, loss_b, 'r-s', label='模型B（3层卷积）', markersize=4)
ax1.set_title("两种模型训练损失对比", fontsize=14)
ax1.set_xlabel("训练轮数 Epoch")
ax1.set_ylabel("损失 Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# 右图：测试准确率对比
ax2.plot(epochs, acc_a, 'b-o', label='模型A（2层卷积）', markersize=4)
ax2.plot(epochs, acc_b, 'r-s', label='模型B（3层卷积）', markersize=4)
ax2.set_title("两种模型测试准确率对比", fontsize=14)
ax2.set_xlabel("训练轮数 Epoch")
ax2.set_ylabel("准确率 Accuracy (%)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("两种模型对比曲线.png", dpi=150, bbox_inches='tight')
print("\n对比曲线图已保存为 两种模型对比曲线.png")
plt.show()
