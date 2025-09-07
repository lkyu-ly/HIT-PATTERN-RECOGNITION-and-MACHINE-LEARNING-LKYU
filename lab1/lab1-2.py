import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split  # 引入数据划分的库
from sklearn.preprocessing import StandardScaler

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


# 定义损失函数（交叉熵损失）
def loss(h, y):
    return (-y * np.log(h) - (1 - y) * np.log(1 - h)).mean()


# 梯度下降算法实现Logistic Regression
def logistic_regression(X, y, learning_rate, iterations):
    X = np.hstack((np.ones((X.shape[0], 1)), X))  # 增加偏置项
    theta = np.zeros(X.shape[1])  # 初始化权重

    for i in range(iterations):
        z = np.dot(X, theta)
        h = sigmoid(z)
        gradient = np.dot(X.T, (h - y)) / y.size  # 计算梯度
        theta -= learning_rate * gradient  # 更新权重

        if (i + 1) % 100 == 0:  # 每100次迭代打印损失
            print(f"Iteration {i+1}, loss: {loss(h, y)}")
    print("theta:", theta)
    return theta


# 训练模型
theta = logistic_regression(
    X_train_scaled,
    y_train,
    learning_rate=0.001,
    iterations=100000
)


# # 画出决策边界
# def plot_decision_boundary(theta, X, y):
#     plt.figure(figsize=(8, 6))
#     plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Set1)

#     # 创建网格用于绘制椭圆决策边界
#     x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
#     y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
#     xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))

#     # # 根据 theta 计算椭圆决策边界
#     # z = (
#     #     theta[0]
#     #     + theta[3] * xx**2  # X1^2
#     #     + theta[4] * yy**2  # X2^2
#     #     + theta[5] * xx * yy  # X1 * X2
#     #     + theta[1] * xx  # X1
#     #     + theta[2] * yy  # X2
#     # )

#     # # 反向标准化
#     # xx_scaled = (xx - scaler.mean_[0]) / scaler.scale_[0]  # 对 xx 进行逆标准化
#     # yy_scaled = (yy - scaler.mean_[1]) / scaler.scale_[1]  # 对 yy 进行逆标准化

#     # # 使用 theta 计算决策边界，注意我们现在用的是 xx_scaled 和 yy_scaled
#     # z = (
#     #     theta[0]
#     #     + theta[3] * xx_scaled**2  # X1^2
#     #     + theta[4] * yy_scaled**2  # X2^2
#     #     + theta[5] * xx_scaled * yy_scaled  # X1 * X2
#     #     + theta[1] * xx_scaled  # X1
#     #     + theta[2] * yy_scaled  # X2
#     # )

#     # 绘制 z = 0 的等高线作为决策边界
#     plt.contour(xx, yy, z, levels=[0], colors="r")

#     plt.xlabel("Feature 1")
#     plt.ylabel("Feature 2")
#     plt.title("Decision Boundary with Ellipse")
#     plt.grid(True)
#     plt.gca().set_aspect("equal", adjustable="box")
#     plt.show()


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
