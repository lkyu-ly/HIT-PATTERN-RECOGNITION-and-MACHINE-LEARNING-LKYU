import os
import torch
from torchvision import datasets, transforms
from PIL import Image
import clip
import numpy as np
from torch.utils.data import random_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# 1. 加载CLIP模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("RN50", device)

# 2. 设置数据集路径并加载caltech数据集
caltech_data_path = "train_data"  # 请确保替换为你的caltech数据集路径
dataset = datasets.ImageFolder(caltech_data_path, transform=preprocess)

# 3. 定义标签（类别），这些标签来自caltech数据集的文件夹名
class_names = dataset.classes

# 4. 将类别名称转换为CLIP可接受的文本格式
text_inputs = torch.cat(
    [clip.tokenize(f"a photo of a {class_name}") for class_name in class_names]
).to(device)

# 5. 计算文本特征
with torch.no_grad():
    text_features = model.encode_text(text_inputs)

# 6. 随机选择10%的数据进行测试
total_samples = len(dataset)
test_size = int(total_samples * 0.1)  # 选择10%的数据
train_size = total_samples - test_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# 7. 将测试集的图像和标签提取出来
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=32, shuffle=True, num_workers=4
)

# 8. 用于记录预测和真实标签
predictions = []
labels = []

# 9. 进行Zero-Shot推理并计算准确率
for batch_idx, (images, batch_labels) in enumerate(
    tqdm(test_loader, desc="Processing images", unit="batch")
):
    images = images.to(device)  # 将数据迁移到GPU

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
