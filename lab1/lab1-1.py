import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sympy import prime

# 加载数据
data = pd.read_csv("data/logistic_data1.csv")
X = data.iloc[:, 0:2].values  # 提取前两列作为特征
y = data.iloc[:, 2].values  # 第三列作为类别标签

# 数据标准化
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 定义sigmoid函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 定义损失函数（交叉熵损失）
def loss(h, y):
    return (-y * np.log(h) - (1 - y) * np.log(1 - h)).mean()


# 梯度下降算法实现Logistic Regression
def logistic_regression(X, y, learning_rate, iterations):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 增加偏置项
    theta = np.zeros(X.shape[1])  # 初始化权重

    for i in range(iterations):
        z = np.dot(X, theta)
        # z = y*theta[2] + x*theta[1] + theta[0]
        # 画图的时候令 z = 0，则可视为直线 y = (theta[0] + theta[1]*x)/theta[2]
        h = sigmoid(z)
        gradient = np.dot(X.T, (h - y)) / y.size  # 计算梯度
        theta -= learning_rate * gradient  # 更新权重

        if (i + 1) % 100 == 0:  # 每100次迭代打印损失
            print(f"Iteration {i+1}, loss: {loss(h, y)}")
    print(theta)
    return theta


# 训练模型
theta = logistic_regression(X_scaled, y, learning_rate=0.1, iterations=1000)


# 画出决策边界
def plot_decision_boundary(theta, X, y):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Set1)

    x_values = [np.min(X[:, 0] - 0.5), np.max(X[:, 1] + 0.5)]
    y_values = -(theta[0] + np.dot(theta[1], x_values)) / theta[2]
    plt.plot(x_values, y_values, label="Decision Boundary")

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    # plt.legend(["class 0", "class 1"])
    plt.show()


# 可视化决策边界
plot_decision_boundary(theta, X_scaled, y)
