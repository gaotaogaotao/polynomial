import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 读取数据
data = pd.read_excel('eyewear_single_lens_outline_analysis.xlsx', sheet_name='Sheet1')
X = data["offset_ratio"].values.reshape(-1, 1)
y = data["Business"].values.reshape(-1, 1)

# 1. 构造2次多项式特征（include_bias=False 表示不自动添加截距项）
poly_features = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly_features.fit_transform(X)

# 2. 训练线性回归模型（核心缺失步骤）
model = LinearRegression()
model.fit(X_poly, y)  # 用多项式特征训练模型

# 3. 生成预测值（核心缺失步骤）
y_pred = model.predict(X_poly)

# 4. 为了让拟合曲线更平滑，按X排序后重新预测（可选但推荐）
# 提取X的排序索引
sorted_idx = np.argsort(X.flatten())
X_sorted = X[sorted_idx]
y_pred_sorted = y_pred[sorted_idx]

# 绘制图像
plt.scatter(X, y, color='blue', label='原始数据')
# 使用排序后的X和预测值绘制平滑曲线
plt.plot(X_sorted, y_pred_sorted, color='red', label='2次多项式回归')
plt.xlabel('平均反射率')
plt.ylabel('时尚度')
plt.title('offset_ratio vs Business')
plt.legend()
plt.grid(alpha=0.3)  # 添加网格线，更易读
plt.show()

# 可选：输出模型参数，方便分析
print(f"回归系数: {model.coef_}")
print(f"截距项: {model.intercept_}")
