import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split  # 用于划分训练集/测试集

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据并处理缺失值
data = pd.read_excel('Fitting.xlsx', sheet_name='Sheet2')
# 剔除缺失值（避免训练报错）
data = data.dropna()

# 2. 定义特征和标签
X = data[["mean_reflectance", "specular_threshold_value", 
            'specular_area_ratio', 'specular_sharpness_laplacian_var',
          'gray_level_variance', 'glcm_contrast', 'glcm_energy', 
          'glcm_entropy', 'orientation_coherence', 'spatial_frequency_high_ratio',
          'color_uniformity_std', 'brightness_gradient_std', 'self_similarity_score']]
y = data["Fashion"].values.ravel()  # 连续值标签

# 3. 划分训练集和测试集（8:2）
# random_state=42 保证划分结果可复现，stratify=None 适用于回归任务
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=None
)

# 4. 特征标准化（仅用训练集拟合scaler，避免数据泄露）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # 测试集仅用训练集的scaler转换

# 5. 训练线性回归模型
lr_reg_model = LinearRegression()
lr_reg_model.fit(X_train_scaled, y_train)

# 6. 对测试集进行预测
y_pred = lr_reg_model.predict(X_test_scaled)

# 7. 绘制测试集真实值vs预测值折线图
plt.figure(figsize=(12, 6))
# 按索引排序（可选，让折线更直观）
index = np.arange(len(y_test))
plt.plot(index, y_test, label='真实值', color='blue', linewidth=2, marker='o')
plt.plot(index, y_pred, label='预测值', color='red', linewidth=2, marker='x')

# 添加图表样式
plt.title('测试集Fashion值：真实值 vs 预测值', fontsize=14)
plt.xlabel('测试集样本索引', fontsize=12)
plt.ylabel('Fashion值', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()  # 适配布局
plt.show()

# 8. 输出模型参数和测试集基本评估指标
print("===== 线性回归模型参数 =====")
for feat, coef in zip(X.columns, lr_reg_model.coef_):
    print(f"{feat}: {coef:.6f}")
print(f"\n截距（Intercept）：{lr_reg_model.intercept_:.6f}")

# 输出测试集预测的平均误差（可选）
mae = np.mean(np.abs(y_test - y_pred))
print(f"\n测试集平均绝对误差（MAE）：{mae:.6f}")