import matplotlib.pyplot as plt

# 数据点
x_points = [1, 2, 4, 8, 16]
y_points = [86.13, 89.07, 89.6, 90.07, 90.97]

# 蓝色叉的坐标
x_cross = 0
y_cross = 81.43

# 创建图形
plt.figure(figsize=(8, 6))

# 绘制折线
plt.plot(x_points, y_points, "bo-", label="coop", markerfacecolor="blue")

# 绘制蓝色叉
plt.scatter(x_cross, y_cross, color="blue", marker="x", s=100, label="zsclip")

# 设置坐标轴范围
plt.xlim(0, 16)
plt.ylim(75, 100)

# 添加标签和标题
plt.xlabel("shots")
plt.ylabel("percent (%)")
plt.title("result")

# 设置y轴为百分比格式
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}%"))

# 显示图例
plt.legend()

# 显示图形
plt.grid(True)
plt.show()
