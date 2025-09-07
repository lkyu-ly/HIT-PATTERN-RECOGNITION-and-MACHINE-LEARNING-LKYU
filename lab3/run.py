import torch
import torch.nn as nn
import torch.optim.adam as adam
from models import AlexNet, ResNet18
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard.writer import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm  # 引入tqdm显示进度条

# torch.backends.cudnn.benchmark = True


def calculate_mean_std(data_loader):
    mean = 0.0
    std = 0.0
    total_images_count = 0
    for images, _ in data_loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images_count += batch_samples
    mean /= total_images_count
    std /= total_images_count
    return mean, std


def prepare_dataloaders(data_dir, batch_size):
    # 先加载整个数据集
    dataset = datasets.ImageFolder(
        data_dir,
        transform=transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),  # 转换为张量
            ]
        ),
    )

    # 计算均值和标准差
    mean, std = calculate_mean_std(DataLoader(dataset, batch_size=1024, shuffle=True))
    print(f"数据集的均值: {mean}")
    print(f"数据集的标准差: {std}")

    # 数据增强的 transform 仅适用于训练集
    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),  # 随机水平翻转
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    # 验证集和测试集的 transform（无数据增强）
    val_test_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    # 划分数据集
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    # 随机打乱数据集
    indices = torch.randperm(len(dataset)).tolist()

    # 根据划分比例选择索引
    train_indices = indices[:train_size]
    val_indices = indices[train_size : train_size + val_size]
    test_indices = indices[train_size + val_size :]

    # 创建子集
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    # 应用转换
    train_dataset.transform = train_transform
    val_dataset.transform = val_test_transform
    test_dataset.transform = val_test_transform

    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=6,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=6,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    num_epochs,
    scheduler,
    save_dir,
    log_dir="./runs",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    writer = SummaryWriter(log_dir)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # tqdm 进度条，显示训练进度
        progress_bar = tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False
        )

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # 每次迭代时更新进度条的损失信息
            progress_bar.set_postfix({"Loss": running_loss / (len(progress_bar) + 1)})

        epoch_loss = running_loss / len(train_loader)
        writer.add_scalar("Loss/train", epoch_loss, epoch)

        # 学习率衰减
        scheduler.step()
        # 验证集评估
        val_loss, val_accuracy = evaluate_model(model, val_loader, criterion)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/val", val_accuracy, epoch)

        print(
            f"Epoch [{epoch+1}/{num_epochs}],\tLoss: {epoch_loss:.4f},\tVal Loss: {val_loss:.4f},\tVal Acc: {val_accuracy:.4f}"
        )
    torch.save(model.state_dict(), save_dir)
    writer.close()


def evaluate_model(model, data_loader, criterion):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    return total_loss / len(data_loader), accuracy


def main():
    data_dir = "./train_data"

    def set_AlexNet():
        batch_size = 192
        num_epochs = 25
        learning_rate = 0.003

        # 准备数据
        train_loader, val_loader, test_loader = prepare_dataloaders(
            data_dir, batch_size
        )

        # 初始化模型
        model = AlexNet(num_classes=101)
        print("Model: AlexNet")

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = adam.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)

        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[12, 20], gamma=0.5)

        return {
            "model": model,
            "criterion": criterion,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "save_dir": "./models/AlexNet.pth",
        }

    def set_ResNet():
        batch_size = 192
        num_epochs = 25
        learning_rate = 0.002

        # 准备数据
        train_loader, val_loader, test_loader = prepare_dataloaders(
            data_dir, batch_size
        )

        # 初始化模型
        model = ResNet18(num_classes=101)
        print("Model: ResNet18")

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = adam.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)

        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[12, 20], gamma=0.5)

        return {
            "model": model,
            "criterion": criterion,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "save_dir": "./models/ResNet18.pth",
        }

    def trainAndTest(model_setting):
        # 训练模型
        train_model(
            model_setting["model"],
            model_setting["train_loader"],
            model_setting["val_loader"],
            model_setting["criterion"],
            model_setting["optimizer"],
            model_setting["num_epochs"],
            model_setting["scheduler"],
            model_setting["save_dir"],
        )

        # 测试集评估，包括损失和准确率
        test_loss, test_accuracy = evaluate_model(
            model_setting["model"],
            model_setting["test_loader"],
            model_setting["criterion"],
        )
        print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

    trainAndTest(set_ResNet())
    trainAndTest(set_AlexNet())


if __name__ == "__main__":
    main()
