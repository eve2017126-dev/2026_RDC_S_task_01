import numpy as np
import pandas as pd
from utils import normalize, split_data, r2_score

# ======================
# 1. 数据加载与预处理
# ======================
# 读取insurance数据集
data = pd.read_csv("../data/insurance.csv")

# 对分类特征进行one-hot编码
data = pd.get_dummies(data) 

# 提取特征和目标变量
X = data.drop("charges", axis=1).values.astype(float)
y = data["charges"].values.reshape(-1, 1)

# 标准化（防止梯度爆炸）
X, X_mean, X_std = normalize(X)
y, y_mean, y_std = normalize(y)

# 划分数据集
X_train, X_test, y_train, y_test = split_data(X, y)

# ======================
# 2. 网络参数初始化
# ======================
input_dim = X_train.shape[1]  # 11个特征
hidden_dim = 16               # 隐藏层维度
output_dim = 1                # 输出层维度：回归任务输出一个连续值
lr = 0.01                     # 学习率：控制参数更新步长

np.random.seed(42)             # 设置随机种子，确保结果可复现

# 初始化网络参数
W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim) 
b1 = np.zeros((1, hidden_dim))
W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
b2 = np.zeros((1, output_dim))

# ======================
# 3. 激活函数
# ======================
def relu(x):
    # ReLU激活函数：引入非线性，帮助模型学习复杂关系
    return np.maximum(0, x)

def relu_grad(x):
    # ReLU的导数：大于0时为1，小于0时为0
    return (x > 0).astype(float)

# ======================
# 4. 前向传播：计算网络的预测值
# ======================
def forward(X):
    Z1 = X @ W1 + b1      # 第一层线性变换
    A1 = relu(Z1)         # ReLU激活（隐藏层，引入非线性）
    Z2 = A1 @ W2 + b2     # 第二层线性变换
    y_pred = Z2           # 回归任务直接输出预测值
    return y_pred, Z1, A1, Z2

# ======================
# 5. 损失函数（计算均方误差MSE）
# ======================
def compute_loss(y_pred, y):
    return np.mean((y_pred - y) ** 2)

# ======================
# 6. 反向传播：根据链式法则计算参数梯度并更新参数
# ======================
def backward(X, y, y_pred, Z1, A1):
    global W1, b1, W2, b2
    m = X.shape[0]
    
    # 输出层梯度
    dZ2 = (y_pred - y) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    # 隐藏层梯度
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_grad(Z1)
    
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    # 参数更新（梯度下降）
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

# ======================
# 7. 训练过程
# ======================
epochs = 500             # 训练轮数
loss_history = []        # 记录每个epoch的损失值，用于可视化

print("="*60)
print("          回归任务训练过程")
print("="*60)

for epoch in range(epochs):
    # 前向传播：计算预测值
    y_pred, Z1, A1, Z2 = forward(X_train)

    # 计算损失
    loss = compute_loss(y_pred, y_train)
    loss_history.append(loss)

    # 反向传播：计算参数梯度并更新参数
    backward(X_train, y_train, y_pred, Z1, A1)

    # 每50轮打印一次损失值
    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d}, Loss: {loss:.6f}")

# ======================
# 8. 测试与评估
# ======================

# 在测试集上评估模型性能
y_test_pred, _, _, _ = forward(X_test)
test_loss = compute_loss(y_test_pred, y_test)

# 反标准化计算原始尺度的损失
y_test_pred_original = y_test_pred * y_std + y_mean
y_test_original = y_test * y_std + y_mean
original_loss = compute_loss(y_test_pred_original, y_test_original)

# 计算R²分数
test_r2 = r2_score(y_test, y_test_pred)
original_r2 = r2_score(y_test_original, y_test_pred_original)

print("="*60)
print("          回归任务测试结果")
print("="*60)
print(f"训练完成！")
print(f"训练集最终损失: {loss_history[-1]:.6f}")
print(f"测试集损失（标准化）: {test_loss:.6f}")
print(f"测试集损失（原始尺度）: {original_loss:.2f}")
print(f"测试集R²分数（标准化）: {test_r2:.4f}")
print(f"测试集R²分数（原始尺度）: {original_r2:.4f}")
print("="*60)