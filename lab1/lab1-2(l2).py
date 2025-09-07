import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split

# 加载数据
data = pd.read_csv("data/logistic_data2.csv")
X = data.iloc[:, 0:2].values  # 提取前两列作为特征

# 特征扩展
X = np.column_stack((X[:, 0], X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 0] * X[:, 1]))
y = data.iloc[:, 2].values  # 第三列作为类别标签

# 划分数据集，70%用于训练，30%用于测试
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 数据标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 定义sigmoid函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 定义损失函数（交叉熵损失 + L2正则化）
def loss(h, y, theta, lambda_):
    # 交叉熵损失
    cross_entropy = (-y * np.log(h) - (1 - y) * np.log(1 - h)).mean()
    # L2正则化项，跳过theta[0] (偏置项)， 不对偏置项进行正则化
    l2_reg = (lambda_ / 2) * np.sum(theta[1:] ** 2)
    return cross_entropy + l2_reg


# 梯度下降算法实现Logistic Regression（包含L2正则化）
def logistic_regression(X, y, learning_rate, iterations, lambda_):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 增加偏置项
    theta = np.zeros(X.shape[1])  # 初始化权重

    for i in range(iterations):
        z = np.dot(X, theta)
        h = sigmoid(z)

        # 计算梯度（包含L2正则化项，但不对偏置项theta[0]进行正则化）
        gradient = (
            np.dot(X.T, (h - y)) / y.size + lambda_ * np.append(0, theta[1:]) / y.size
        )
        theta -= learning_rate * gradient  # 更新权重

        if (i + 1) % 100 == 0:  # 每100次迭代打印损失
            print(f"Iteration {i+1}, loss: {loss(h, y, theta, lambda_)}")

    print("theta:", theta)
    return theta


# 训练模型，设置L2正则化系数lambda_，如0.1
lambda_ = 0.005
theta = logistic_regression(
    X_train_scaled, y_train, learning_rate=0.001, iterations=100000, lambda_=lambda_
)


# 预测函数，使用训练好的theta对数据进行预测
def predict(X, theta):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 为输入数据增加偏置项
    probabilities = sigmoid(np.dot(X, theta))  # 计算每个数据点的概率
    return probabilities >= 0.5  # 根据概率是否大于0.5，返回类别标签


# 预测函数，使用训练好的theta对数据进行预测
def predict(X, theta):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 为输入数据增加偏置项
    probabilities = sigmoid(np.dot(X, theta))  # 计算每个数据点的概率
    return probabilities >= 0.5  # 根据概率是否大于0.5，返回类别标签


# 使用测试集进行预测
y_pred = predict(X_test_scaled, theta)

# 计算准确率
correct = np.sum(y_pred == y_test)
incorrect = np.sum(y_pred != y_test)

print(f"Test Result: Correct: {correct}, Incorrect: {incorrect}")
print(f"Accuracy: {correct / len(y_test)}")
