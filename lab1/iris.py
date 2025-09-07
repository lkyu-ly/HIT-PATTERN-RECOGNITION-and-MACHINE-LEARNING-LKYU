import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt 

# 加载数据
train_data = pd.read_csv("data/iris_train.csv")
test_data = pd.read_csv("data/iris_val.csv")

# 特征和标签
X_train = train_data.iloc[:, :-1].values  # 特征
y_train = train_data.iloc[:, -1].values  # 类别标签

X_test = test_data.iloc[:, :-1].values
y_test = test_data.iloc[:, -1].values


# 将标签转换为one-hot编码
def one_hot_encode(y, num_classes):
    return np.eye(num_classes)[y]


num_classes = len(np.unique(y_train))  # 获取类别数量
y_train_one_hot = one_hot_encode(y_train, num_classes)

# 数据标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
pass


# Softmax函数
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # 为了数值稳定性，减去最大值
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# 损失函数（交叉熵损失）
def cross_entropy_loss(h, y):
    return -np.mean(np.sum(y * np.log(h + 1e-8), axis=1))  # 1e-8是为了防止log(0)


# 梯度下降算法实现多分类Logistic Regression
def logistic_regression(X, y, learning_rate, iterations, num_classes):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 增加偏置项
    theta = np.zeros((X.shape[1], num_classes))  # 初始化权重
    loss_values = []  # 用于存储损失值
    iterations_list = []  # 用于存储迭代次数

    for i in range(iterations):
        z = np.dot(X, theta)
        h = softmax(z)
        gradient = np.dot(X.T, (h - y)) / y.shape[0]  # 计算梯度
        theta -= learning_rate * gradient  # 更新权重

        # 每10000次迭代记录一次损失
        if (i + 1) % 10000 == 0:
            current_loss = cross_entropy_loss(h, y)
            loss_values.append(current_loss)
            iterations_list.append(i + 1)
            print(f"Iteration {i+1}, loss: {current_loss}")

    # 绘制损失值随迭代次数变化的图像
    plt.figure(figsize=(10, 6))
    plt.plot(iterations_list, loss_values, label="Loss")

    # 在每25000次迭代的倍数上显示损失值
    for iteration, loss in zip(iterations_list, loss_values):
        if iteration % 25000 == 0:
            plt.text(iteration, loss, f"{loss:.4f}", fontsize=10, ha="right")

    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.title("Loss over Iterations")
    plt.legend()
    plt.show()

    print("Final theta:", theta)
    return theta


# 训练模型
theta = logistic_regression(
    X_train_scaled,
    y_train_one_hot,
    learning_rate=0.1,
    iterations=200000,
    num_classes=num_classes,
)


# 预测函数，使用训练好的theta对数据进行预测
def predict(X, theta):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 为输入数据增加偏置项
    z = np.dot(X, theta)
    probabilities = softmax(z)
    return np.argmax(probabilities, axis=1)  # 返回概率最大的类别


# 使用测试集进行预测
y_pred = predict(X_test_scaled, theta)

# 计算准确率
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy}")
