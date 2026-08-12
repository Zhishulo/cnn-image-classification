import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms


# ========== 1. 复现训练时的模型结构（必须和训练完全一致） ==========
class CNN_B(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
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


# ========== 2. 加载训练好的模型 ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_B().to(DEVICE)
# 加载你训练好的权重文件
model.load_state_dict(torch.load("模型B_深层大容量.pth", map_location=DEVICE))
model.eval()  # 切换到评估模式，关闭Dropout
print("模型加载成功，准备识别...")


# ========== 3. 核心：手写图片预处理（对应作业的裁剪/变换过程） ==========
def preprocess_image(image_path):
    # 步骤1：读取图片，转灰度图
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"找不到图片：{image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 步骤2：二值化 + 反色（白底黑字 → 黑底白字，和MNIST数据集格式一致）
    # OTSU自动阈值，适配不同光照
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 步骤3：轮廓检测，裁剪出数字区域（去掉多余空白背景）
    coords = cv2.findNonZero(binary)  # 找到所有白色像素（数字）的坐标
    x, y, w, h = cv2.boundingRect(coords)  # 获取数字的外接矩形

    # 给数字四周加一点边距，避免贴边
    pad = max(w, h) // 4
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(gray.shape[1], x + w + pad)
    y2 = min(gray.shape[0], y + h + pad)
    cropped = binary[y1:y2, x1:x2]  # 裁剪后的数字区域

    # 步骤4：补成正方形，数字居中（MNIST是正方形输入）
    height, width = cropped.shape
    square_size = max(height, width)
    # 创建黑色正方形画布
    square_img = np.zeros((square_size, square_size), dtype=np.uint8)
    # 把数字放到正方形中央
    y_offset = (square_size - height) // 2
    x_offset = (square_size - width) // 2
    square_img[y_offset:y_offset + height, x_offset:x_offset + width] = cropped

    # 步骤5：缩放到 28×28（和训练输入尺寸完全一致）
    resized = cv2.resize(square_img, (28, 28), interpolation=cv2.INTER_AREA)

    # 步骤6：转张量 + 标准化（和训练时的Normalize参数完全相同）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    # 增加batch维度，变成 [1, 1, 28, 28]
    input_tensor = transform(resized).unsqueeze(0).to(DEVICE)

    return input_tensor, resized


# ========== 4. 识别预测函数 ==========
def predict_digit(image_path):
    input_tensor, processed_img = preprocess_image(image_path)

    with torch.no_grad():  # 推理不计算梯度
        output = model(input_tensor)
        # 取概率最大的类别
        pred_class = output.argmax(dim=1).item()
        # 计算置信度
        confidence = torch.softmax(output, dim=1).max().item()

    # 显示预处理后的28×28图片，验证模型“看到”的效果
    display_img = cv2.resize(processed_img, (280, 280), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("预处理图像（原28×28，放大10倍显示）", display_img)

    print("=" * 30)
    print(f"预测数字：{pred_class}")
    print(f"置信度：{confidence * 100:.2f}%")
    print("=" * 30)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return pred_class, confidence


# ========== 5. 运行识别 ==========
if __name__ == "__main__":
    # 替换成你自己的手写图片路径（需先用 path.py 训练并得到 模型B_深层大容量.pth）
    image_path = "samples/0.jpg"
    predict_digit(image_path)
