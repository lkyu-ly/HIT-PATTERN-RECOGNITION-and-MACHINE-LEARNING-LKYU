# import cupy as np
import numpy as np
import torch
import torch.nn as nn
import torch.optim.adam as adam
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard.writer import SummaryWriter


# 自定义 MNIST 数据集加载类
class MNISTDataset(Dataset):
    def __init__(self, images_path, labels_path):
        self.images = self.load_images(images_path)
        self.labels = self.load_labels(labels_path)

    def load_images(self, path):
        with open(path, "rb") as f:
            f.read(16)  # 先读前16个字节跳过头部信息，此时文件指针指向数据部分
            return np.fromfile(f, dtype=np.uint8).reshape(-1, 1, 28, 28)

    def load_labels(self, path):
        with open(path, "rb") as f:
            f.read(8)  # 先读前16个字节跳过头部信息，此时文件指针指向数据部分
            return np.fromfile(f, dtype=np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.images[idx], dtype=torch.float32), torch.tensor(
            self.labels[idx], dtype=torch.long
        )


# 数据准备与加载
train_dataset = MNISTDataset(
    "./mnist/train-images.idx3-ubyte", "./mnist/train-labels.idx1-ubyte"
)
test_dataset = MNISTDataset(
    "./mnist/t10k-images.idx3-ubyte", "./mnist/t10k-labels.idx1-ubyte"
)

train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_data, val_data = torch.utils.data.random_split(
    train_dataset, [train_size, val_size]
)

train_loader = DataLoader(
    train_data, batch_size=2048, shuffle=True, num_workers=12, pin_memory=True
)
val_loader = DataLoader(
    val_data, batch_size=2048, shuffle=False, num_workers=12, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=2048, shuffle=False, num_workers=12, pin_memory=True
)


# 构建 MLP 模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)  # 输入层
        self.dropout1 = nn.Dropout(0.5)  # Dropout 层
        self.fc2 = nn.Linear(128, 64)  # 隐藏层
        self.dropout2 = nn.Dropout(0.5)  # Dropout 层
        self.fc3 = nn.Linear(64, 10)  # 输出层

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)  # 应用 Dropout
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)  # 应用 Dropout
        x = self.fc3(x)
        return x


# 初始化模型并迁移到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)

# 定义损失函数与优化器
criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
optimizer = adam.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
# optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)


# # 学习率调度器
# scheduler = optim.lr_scheduler.LambdaLR(
#     optimizer, lr_lambda=lambda epoch: 1 / (epoch + 1)
# )


# 训练模型并可视化训练过程
writer = SummaryWriter()

num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # 迁移数据到 GPU
        optimizer.zero_grad()  # 梯度清零
        outputs = model(images)  # 前向传播
        loss = criterion(outputs, labels)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数

        running_loss += loss.item()

    # # 学习率调度
    # scheduler.step()

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)  # 迁移数据到 GPU
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

    # 记录损失到 TensorBoard
    writer.add_scalar("Loss/train", running_loss / len(train_loader), epoch)
    writer.add_scalar("Loss/val", val_loss / len(val_loader), epoch)
    print(
        f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {running_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}"
    )

writer.close()

# 测试模型
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)  # 迁移数据到 GPU
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Accuracy of the model on the test set: {100 * correct / total:.2f}%")


# 保存模型
torch.save(model.state_dict(), "./model/mnist_mlp_paras.pth")
torch.save(model, "./model/mnist_mlp.pth")
