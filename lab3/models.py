import torch
import torch.nn as nn


class AlexNet(nn.Module):

    # def __init__(self, num_classes=101):  # Caltech101有101个类别
    #     """
    #     AlexNet 原版网络结构
    #     """
    #     super(AlexNet, self).__init__()
    #     self.features = nn.Sequential(
    #         nn.Conv2d(3, 96, kernel_size=11, stride=4),
    #         nn.ReLU(),
    #         nn.MaxPool2d(kernel_size=3, stride=2),
    #         nn.Conv2d(96, 256, kernel_size=5, padding=2),
    #         nn.ReLU(),
    #         nn.MaxPool2d(kernel_size=3, stride=2),
    #         nn.Conv2d(256, 384, kernel_size=3, padding=1),
    #         nn.ReLU(),
    #         nn.Conv2d(384, 384, kernel_size=3, padding=1),
    #         nn.ReLU(),
    #         nn.Conv2d(384, 256, kernel_size=3, padding=1),
    #         nn.ReLU(),
    #         nn.MaxPool2d(kernel_size=3, stride=2),
    #     )
    #     self.classifier = nn.Sequential(
    #         # nn.Dropout(),
    #         nn.Linear(256 * 5 * 5, 4096),
    #         nn.ReLU(),
    #         nn.Dropout(0.5),
    #         nn.Linear(4096, 4096),
    #         nn.ReLU(),
    #         nn.Dropout(0.5),
    #         nn.Linear(4096, num_classes),
    #     )

    def __init__(self, num_classes=101):  # Caltech101 有 101 个类别
        """
        修改的 AlexNet 网络结构，加入了批标准化
        """
        super(AlexNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=2),  # 第1层卷积
            # nn.BatchNorm2d(64),  # 批标准化, 卷积层前的输入维度与批标准化后的通道数匹配
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),  # 第2层卷积
            # nn.BatchNorm2d(192),  # 批标准化
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),  # 第3层卷积
            # nn.BatchNorm2d(384),  # 批标准化
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),  # 第4层卷积
            # nn.BatchNorm2d(384),  # 批标准化
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),  # 第5层卷积
            # nn.BatchNorm2d(256),  # 批标准化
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


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()

        # 第一个卷积层，3x3 卷积，步幅由传入的 stride 参数决定，是否改变输出大小
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)

        # 第二个卷积层，3x3 卷积，步幅始终为1，保持特征图大小
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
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
        # 执行第一个卷积，批标准化和 ReLU 激活函数
        out = nn.ReLU(inplace=True)(self.bn1(self.conv1(x)))
        # 执行第二个卷积，批标准化
        out = self.bn2(self.conv2(out))
        # 将输入加到输出上（跳跃连接）
        out += self.shortcut(x)
        # 再次使用 ReLU 激活函数
        out = nn.ReLU(inplace=True)(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=101):
        super(ResNet, self).__init__()
        self.in_planes = 64

        # 初始卷积层（7x7 卷积）和批标准化，步幅为2，减小特征图大小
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
