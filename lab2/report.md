# 模式识别与机器学习 实验二 <br/> 实验报告

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> 韩律元，2022111817 </div> </center>

## 实验任务

1. 使用 pytorch 框架训练一个 MLP（多层感知机）
2. 使用自己构建的 MLP 来对 minist 手写数据集进行分类任务
3. 通过 tensorboard 可视化网络的训练过程（loss 函数的变化）

## 实验环境

软件环境：

- Windows 11;
- WSL Debian;
- Python 3.9.19;
- torch 2.4.1+cu124
- VSCode

硬件：

- CPU: AMD Ryzen 5 7500F;
- GPU: NVIDIA GeForce RTX 4060Ti 16GB;
- RAM: 32GB

## 实验过程、结果与分析

### 数据集和预处理

定义并重写 `Dataset` 类，用于加载 minist 数据集。由于实验使用的 minit 数据集为 ubyte 格式，因此需要对其进行预处理，将其转换为 numpy 数组。读入的时候记得跳过前 16 个字节的头部信息，以从真正的图像数据开始。读入数据和参数使用 `numpy.fromfile()` 函数，数据类型为 `uint8`。下面以 `load_images()` 函数为例，展示如何读取数据并预处理：

```python
def load_images(self, path):
        with open(path, "rb") as f:
            f.read(16)  # 先读前 16 个字节跳过头部信息，此时文件指针指向数据部分
            return np.fromfile(f, dtype=np.uint8).reshape(-1, 1, 28, 28)
```

其他函数如 `__len__()` 和 `__getitem__()` 同样需要重写，用于返回数据集的大小和获取数据。

数据集类型定义完毕后，可以实例化该类，并将其传入 `DataLoader` 中进行数据加载。下面以 `train_loader` 为例，展示如何加载训练集，其他类别数据集的加载方式类似：

```python
数据准备与加载
train_dataset = MNISTDataset(
    "./mnist/train-images.idx3-ubyte", "./mnist/train-labels.idx1-ubyte"
)
# 定义训练集大小
train_size = int(0.8 * len(train_dataset))
# 加载训练集
train_loader = DataLoader(
    train_data, batch_size=1024, shuffle=True, num_workers=4, pin_memory=True
)
```

### 模型定义

针对 minist 数据集，定义一个简单的多层感知机（MLP）模型，该模型由输入层，一个隐藏层和输出层组成。对于大小为 28\*28 的图像，输入层的大小为单个像素的输入，并通过 `nn.Linear()` 函数进行线性变换，输出层的大小为 128, 随后经 `nn.Dropout()` 函数进行一半的随机神经元丢弃，再经一个 `nn.Linear()` 隐藏层变为 64 个输出，随机丢弃一半后进入输出层，最后分类到 10 个类别。

与之相匹配的前馈过程，激活函数为 `nn.ReLU()`，总体模型结构如下：

```python
构建 MLP 模型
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
```

### 训练过程

定义损失函数为 `nn.CrossEntropyLoss()`，优化器为 `optim.Adam()`，使用如下超参数进行模型训练：

|        超参数         | 采用值 |
| :-------------------: | :----: |
| 训练轮数 `num_epochs` |   30   |
|      学习率 `lr`      | 0.002  |
| 正则化 `weight_decay` |  1e-5  |

### 训练结果

```text
Accuracy of the model on the test set: 93.80%
```

可见，训练过程中的准确率达到了 93.80%，模型的训练过程可视化如下：

<img src="images/image-1.png" alt="alt text"  />

## 实验总结

本次实验主要是对 pytorch 框架的使用，熟悉 MLP 模型的构建、训练、可视化等过程。通过实验，我对 pytorch 用于构建机器学习模型的使用方法有了更深入的理解，对深度学习有了更深入的认识。MLP 的构建颇有我印象中神经元网络的样子，可以通过几层简单神经元的组合来一个基础的智能，便于理解。
