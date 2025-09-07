# 模式识别与机器学习 实验四 <br/> 实验报告

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> 韩律元，2022111817 </div> </center>

## 实验要求

1. 用 Transformer 模型(预训练的 CLIP)实现对图像的 zero-shot 分类。
2. 将固定的提示词（prompt）依据《CoOp》中的方式替换为可学习的 text embedding，再次对图像进行分类。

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

## 实验过程

### CLIP 模型 zero-shot 分类

CLIP 是一种无监督的文本到图像的转换模型，可以将文本描述转换为图像特征。本实验使用 CLIP 模型对图像进行 zero-shot 分类。

#### CLIP 的代码运行原理

CLIP 模型的训练数据集是包含图像和文本的对，训练时，模型会学习到图像和文本的相似性，并将文本转换为图像特征。其核心思想是通过对比学习来同时训练图像编码器和文本编码器，使得它们在同一潜在空间中共享相似的表示。CLIP 通过构建一个对比损失函数，确保在嵌入空间中，图像与描述该图像的文本向量的相似度尽可能高，而与其他随机文本或图像的相似度尽可能低。

代码实现上，在数据预处理过程中，图像和文本会被输入到模型中，图像通常经过如 ResNet 或 Vision Transformer（ViT）图像编码器处理，而文本则通过预训练的语言模型（如 Transformer 结构）进行编码。图像和文本都被转换为固定维度的向量表示，这些向量就是图像和文本的特征。然后，CLIP 使用了一个对比损失函数（通常是信息熵的形式），通过计算图像和文本的余弦相似度来衡量它们的匹配程度。

对于每一对图像和文本，CLIP 模型会计算它们各自的特征向量，并计算它们之间的相似度。如果图像和文本是匹配的，模型会通过梯度下降的方式，增加它们的相似度；如果它们不匹配，则会减少相似度。通过这种方式，CLIP 逐渐学会了如何将图像和文本映射到一个共享的表示空间，使得相似的图像和文本向量在该空间中的距离更近。训练过程和零样本分类过程如下图所示：

![](images/CLIP.png)

在 CLIP 模型中，Transformer 结构主要用于处理文本输入，将文本转换为高维的向量表示。CLIP 的模型架构包含两个主要的组件：图像编码器和文本编码器。其中，**文本编码器** 是基于 Transformer 结构的，采用了与 BERT、GPT 等模型相似的自注意力机制（self-attention），用于捕捉文本中的语义信息。

在 CLIP 中，文本编码器的任务是将输入的文本（例如一个句子或一段描述）转换成一个固定维度的向量表示。在这个过程中，Transformer 模型的自注意力机制会使得模型能够关注文本中各个词之间的相互关系，而不仅仅是单个词的意义。这种机制帮助模型捕捉到文本中的全局语境，从而能生成更富有语义信息的文本嵌入向量。

#### CLIP 分类 caltech101 数据集

本次实验使用的 CLIP 的具体型号为 `RN50`，即视觉模型为 `ResNet50` 的 CLIP。

构建了如下的代码 `use.py`，代码主要参考了 CLIP 官方 Readme 的 [Zero-Shot Prediction](https://github.com/openai/CLIP?tab=readme-ov-file#zero-shot-prediction) 部分，实现了对 `caltech101` 数据集的 zero-shot 分类。代码主体部分如下：

```python
1. 加载 CLIP 模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("RN50", device)

# 2. 设置数据集路径并加载 caltech 数据集
caltech_data_path = "train_data"  # 请确保替换为你的 caltech 数据集路径
dataset = datasets.ImageFolder(caltech_data_path, transform=preprocess)

# 3. 定义标签（类别），这些标签来自 caltech 数据集的文件夹名
class_names = dataset.classes

# 4. 将类别名称转换为 CLIP 可接受的文本格式
text_inputs = torch.cat(
    [clip.tokenize(f"a photo of a {class_name}") for class_name in class_names]
).to(device)

# 5. 计算文本特征
with torch.no_grad():
    text_features = model.encode_text(text_inputs)

# 6. 随机选择 10%的数据进行测试
total_samples = len(dataset)
test_size = int(total_samples * 0.1)  # 选择 10%的数据
train_size = total_samples - test_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# 7. 将测试集的图像和标签提取出来
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=32, shuffle=True, num_workers=4
)

# 8. 用于记录预测和真实标签
predictions = []
labels = []

# 9. 进行 Zero-Shot 推理并计算准确率
for batch_idx, (images, batch_labels) in enumerate(
    tqdm(test_loader, desc="Processing images", unit="batch")
):
    images = images.to(device)  # 将数据迁移到 GPU

    # 计算图像特征
    with torch.no_grad():
        image_features = model.encode_image(images)

    # 归一化图像特征
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    # 计算图像与文本的相似度
    similarity = image_features @ text_features.T

    # 获取每张图像的预测类别（相似度最高的类别）
    _, predicted_idx = similarity.max(dim=-1)

    # 记录预测值和真实标签
    predictions.extend(predicted_idx.cpu().numpy())
    labels.extend(batch_labels.cpu().numpy())

# 10. 计算分类准确率
accuracy = accuracy_score(labels, predictions)
print(f"Classification Accuracy: {accuracy * 100:.2f}%")
```

运行代码进行 zero-shot 分类，得到的结果如下：

```text
Classification Accuracy: 80.16%
```

与实验三构建的 AlexNet 模型和 ResNet18 模型相比，CLIP 模型的准确率有所提升。但是 AlexNet 和 ResNet18 模型都需要划分数据集进行训练，而 CLIP 模型不需要，却可以直接使用预训练的模型进行更高准确率的分类，这体现了基于 Transformer 模型的优势。

### 使用 CoOp 方式实现可学习的 text embedding

CoOp 是一种基于文本嵌入的零样本分类方法，其核心思想是通过学习文本嵌入的方式来实现零样本分类。

#### 具体要求

使用 CoOp 的 prompt，在 Caltech101 上进行图片分类

- M = 16 (训练 16 个 embedding)
- end (class token 位于可训练 embedding 后面)
- 建议分别尝试 1, 2, 4 shot
- 其他设置不必与原论文保持一致

#### 实验步骤

根据 CoOp 的 [官方仓库的说明](https://github.com/KaiyangZhou/CoOp/blob/main/COOP.md#few-shot-learning)，使用如下命令进行分类测试：

**CLIP + CoOp (M = 16, end)**:

- 1 shot: `bash scripts/coop/main.sh caltech101 rn50_ep50 end 16 1 False`
- 2 shots: `bash scripts/coop/main.sh caltech101 rn50_ep100 end 16 2 False`
- 4 shots: `bash scripts/coop/main.sh caltech101 rn50_ep100 end 16 4 False`
- 8 shots: `bash scripts/coop/main.sh caltech101 rn50 end 16 8 False`

#### 实验结果

为降低实验结果的随机性，准确率应选取 3 个不同随机种子的实验结果的平均值。

##### 1 shot

部分输出如下：

```text
Setting fixed seed: 1
=> result
* total: 2,465
* correct: 2,127
* accuracy: 86.3%*
* error: 13.7%
* macro_f1: 81.5%

Setting fixed seed: 2
=> result
* total: 2,465
* correct: 2,149
* accuracy: 87.2%*
* error: 12.8%
* macro_f1: 83.0%

Setting fixed seed: 3
=> result
* total: 2,465
* correct: 2,093
* accuracy: 84.9%*
* error: 15.1%
* macro_f1: 78.8%
```

三次实验的平均准确率为 **86.13%**。

##### 2 shot

部分输出如下：

```text
Setting fixed seed: 1
=> result
* total: 2,465
* correct: 2,207
* accuracy: 89.5%
* error: 10.5%
* macro_f1: 84.9%

Setting fixed seed: 2
=> result
* total: 2,465
* correct: 2,143
* accuracy: 86.9%
* error: 13.1%
* macro_f1: 83.7%

Setting fixed seed: 3
=> result
* total: 2,465
* correct: 2,172
* accuracy: 88.1%
* error: 11.9%
* macro_f1: 83.0%
```

三次实验的平均准确率为 **89.07%**。

##### 4 shot

部分输出如下：

```text
Setting fixed seed: 1
=> result
* total: 2,465
* correct: 2,197
* accuracy: 89.1%
* error: 10.9%
* macro_f1: 84.5%

Setting fixed seed: 2
=> result
* total: 2,465
* correct: 2,218
* accuracy: 90.0%
* error: 10.0%
* macro_f1: 85.7%

Setting fixed seed: 3
=> result
* total: 2,465
* correct: 2,211
* accuracy: 89.7%
* error: 10.3%
* macro_f1: 85.4%
```

三次实验的平均准确率为 **89.6%**。

##### 8 shot

部分输出如下：

```text
Setting fixed seed: 1
=> result
* total: 2,465
* correct: 2,213
* accuracy: 89.8%
* error: 10.2%
* macro_f1: 85.6%

Setting fixed seed: 2
=> result
* total: 2,465
* correct: 2,240
* accuracy: 90.9%
* error: 9.1%
* macro_f1: 86.8%

Setting fixed seed: 3
=> result
* total: 2,465
* correct: 2,207
* accuracy: 89.5%
* error: 10.5%
* macro_f1: 85.0%
```

三次实验的平均准确率为 **90.07%**。

##### 16 shot

三次实验的平均准确率为 **90.97%**。

### 实验总结

比较 zero-shot CLIP 与 CoOp 在 Caltech101 测试集上的性能，绘图如下：

<img src="images/result.png" style="zoom: 67%;" />

可以看出，随着样本数量的增加，CoOp 分类的准确率有所提升，而且均高于 zero-shot CLIP。

#### 一种对 transformer block 的修改方法

可以在每个 transformer block 中增加一个 self-attention 层，以增强模型的表达能力。
