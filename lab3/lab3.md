# 模式识别与机器学习 实验三 <br/> 实验报告

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> 韩律元，2022111817 </div> </center>

## 实验要求

1. 基于 PyTorch 实现 AlexNet 结构
2. 在 Caltech101 数据集上进行验证，并结合指标和曲线分析结果
3. 使用 tensorboard 进行训练数据可视化
   - Loss 曲线
4. 如有条件，尝试不同参数的影响（还有不同的优化算法），尝试其他网络结构（如 LeNet，ResNet 等）
5. 添加两种数据增强方法（Data Augmentation）；添加 Dropout 正则化方法，比较添加前后模型效果，并分析原因
6. 不使用 `torchvision.models.AlexNet`

## 实验环境

软件环境：

- Windows 11;
- WSL Debian;
- Python 3.9.19;
- VSCode

硬件：

- CPU: AMD Ryzen 5 7500F;
- GPU: NVIDIA GeForce RTX 4060Ti 16GB;
- RAM: 32GB

## 实验过程、结果及分析

### 数据集和预处理

Caltech101 数据集包含 101 类物体，每个类别包含数十到数百张图片。由于符合按文件夹为标签分类的图像数据集特点，可以使用使用 `torchvision.dataset = datasets.ImageFolder` 加载，并同时进行 resize 和张量化。

```python
dataset = datasets.ImageFolder(
        data_dir,
        transform=transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),  # 转换为张量
            ]
        ),
    )
```

<div STYLE="page-break-after: always;"></div>

处理数据使用了如下方法：

1. 图片张量归一化

   编写代码统计数据集所有图片的均值和方差，并对图片张量进行归一化处理。

   ```python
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
   ```

2. 数据增强

   编写代码仅对训练集进行数据增强，包括大小缩放、随机裁剪、随机水平翻转。在此处一并对图片应用了归一化处理。

   ```python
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
   # ……
   # 应用转换
   train_dataset.transform = train_transform
   ```

### 模型实现

代码实现了 针对小型数据集优化参数的 AlexNet 和 ResNet18 两种网络结构, 模块化存放在 `models.py` 文件中。

AlexNet 网络结构如下：

```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=101):  # Caltech101 有 101 个类别
        """
        修改的 AlexNet 网络结构，加入了批标准化
        """
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=2),  # 第 1 层卷积
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),  # 第 2 层卷积
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),  # 第 3 层卷积
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),  # 第 4 层卷积
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),  # 第 5 层卷积
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 13 * 13, 2048),  # 全连接层 1
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),  # 全连接层 2
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes),  # 输出层
        )
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

相较于原版 AlexNet 网络结构。第一层为 64 通道，核为 7x7，步幅为 2，其余层的通道数和核大小也做出了相应的调整。全连接层的神经元数目减少，第一层为 2048，第二层为 1024。输入到全连接层的特征图尺寸变为 256\*13\*13，并增加了多个 dropout 层。实践证明，修改版的 AlexNet 在此数据集上效果更好，过拟合问题得到缓解。

ResNet18 网络结构如下：

```python
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        # 第一个卷积层，3x3 卷积，步幅由传入的 stride 参数决定，是否改变输出大小
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 第二个卷积层，3x3 卷积，步幅始终为 1，保持特征图大小
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # 如果输入输出通道数不一致或需要改变尺寸，则使用卷积调整输入的尺寸和通道数
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )
    def forward(self, x):
        out = nn.ReLU(inplace=True)(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = nn.ReLU(inplace=True)(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=101):
        super(ResNet, self).__init__()
        self.in_planes = 64
        # 初始卷积层（7x7 卷积）和批标准化，步幅为 2，减小特征图大小
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # 残差层构建，使用 _make_layer 方法生成多个 BasicBlock
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        # 自适应平均池化，将特征图缩小到 1x1
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 全连接层，将特征图映射到类别数
        self.fc = nn.Linear(512 * block.expansion, num_classes)
    def _make_layer(self, block, planes, num_blocks, stride):
        # 根据 stride 参数和 planes 生成多个 BasicBlock，并调整输入输出维度
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    def forward(self, x):
        x = nn.ReLU(inplace=True)(self.bn1(self.conv1(x)))  # 初始卷积层
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(x)  # 最大池化层
        # 通过各个残差层
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # 自适应平均池化，将输出的特征图大小调整为 1x1
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        # 最终全连接层映射到类别
        x = self.fc(x)
        return x


def ResNet18(num_classes=101):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)
```

ResNet18 是 ResNet 系列网络中较为轻量的一种，由于残差结构的引入，在此数据集上效果更优。

### 超参数设置

由于同时实现两个模型，未了方便管理超参数，使用模块化的方法储存模型的所有配置：

1. 对于 AlexNet，使用如下超参数, 并引入正则化和学习率衰减策略：

   |    超参数     |                   数值                   |
   | :-----------: | :--------------------------------------: |
   |  batch_size   |                   192                    |
   |     epoch     |                    25                    |
   | learning_rate |                  0.003                   |
   | weight_decay  |                   5e-4                   |
   |  MultiStepLR  | milestones = [12, 20], <br/> gamma = 0.5 |

   字典形式的超参数作为返回值，便于调用。

   ```python
   def set_AlexNet():
       batch_size = 192
       num_epochs = 25
       learning_rate = 0.003

       # 准备数据
       train_loader, val_loader, test_loader = prepare_dataloaders(
           data_dir, batch_size)

       # 初始化模型
       model = AlexNet(num_classes=101)
       print("Model: AlexNet")

       # 损失函数和优化器
       criterion = nn.CrossEntropyLoss()
       optimizer = adam.Adam(model.parameters(), lr=learning_rate,
           weight_decay=5e-4)
       scheduler = lr_scheduler.MultiStepLR(optimizer,milestones=[12, 20],
           gamma=0.5)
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
   ```

2. 对于 ResNet18，使用如下超参数：

   |    超参数     |                   数值                   |
   | :-----------: | :--------------------------------------: |
   |  batch_size   |                   192                    |
   |     epoch     |                    25                    |
   | learning_rate |                  0.002                   |
   | weight_decay  |                   5e-4                   |
   |  MultiStepLR  | milestones = [12, 20], <br/> gamma = 0.5 |

   代码与 AlexNet 类似，不再赘述。

### 训练过程

训练中每一个 epoch 都进行训练和验证，并记录训练过程中的 loss 和准确率。

```python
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
```

### 训练结果与分析

训练日志记录如下：

```log
AlexNet
数据集的均值: tensor([0.5459, 0.5288, 0.5022])
数据集的标准差: tensor([0.2424, 0.2393, 0.2409])
Epoch [5/25],   Loss: 2.9907,   Val Loss: 2.8318,       Val Acc: 0.3691
Epoch [10/25],  Loss: 1.8851,   Val Loss: 1.8567,       Val Acc: 0.5802
Epoch [15/25],  Loss: 1.2381,   Val Loss: 1.5280,       Val Acc: 0.6471
Epoch [20/25],  Loss: 0.8769,   Val Loss: 1.4831,       Val Acc: 0.6505
Epoch [25/25],  Loss: 0.5820,   Val Loss: 1.4058,       Val Acc: 0.6782
Test Loss: 1.3787, Test Accuracy: 0.6847

ResNet18
数据集的均值: tensor([0.5459, 0.5288, 0.5022])
数据集的标准差: tensor([0.2424, 0.2393, 0.2409])
Model: ResNet18
Epoch [5/25],   Loss: 2.4545,   Val Loss: 3.2294,       Val Acc: 0.2987
Epoch [10/25],  Loss: 1.4090,   Val Loss: 2.1490,       Val Acc: 0.4833
Epoch [15/25],  Loss: 0.5327,   Val Loss: 1.2911,       Val Acc: 0.6655
Epoch [20/25],  Loss: 0.2300,   Val Loss: 1.6121,       Val Acc: 0.6367
Epoch [25/25],  Loss: 0.0136,   Val Loss: 0.8569,       Val Acc: 0.7878
Test Loss: 0.9246, Test Accuracy: 0.7779
```

最终，AlexNet 的准确率为 **68.47%**，ResNet18 的准确率为 **77.79%**，显然，ResNet18 的准确率更高。但是两者的准确率均未达到很高水平，这是由于数据集中数据存在相当一部分普通人都难以分辨的数据，且模型过于简单，难以拥有类似人的注意力和特征学习能力。

TensorBoard 可视化训练过程：

![AlexNet_loss_acc.png](./img/tb.png)

## 总结

本实验中我们学习并掌握了两种模型，AlexNet 和 ResNet18，并在 CIFAR-10 数据集上进行了训练和测试。我们发现，AlexNet 的准确率较低，而 ResNet18 的准确率略高。通过实验，基本了解了卷积神经网络的基本原理、结构、训练方法、超参数设置等，并在图像分类这一实际任务上进行实践，对卷积神经网络有了更深入的理解。
