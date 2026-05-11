import numpy as np
import pandas as pd
from utils import normalize, one_hot, split_data, confusion_matrix

# ======================
# 1. 数据加载与预处理
# ======================

# 加载数据集
data = pd.read_csv("../data/startup_data.csv")

# 数据预处理
X = data.drop(["Startup Name", "Profitable"], axis=1)  # 去除无关特征
X = pd.get_dummies(X).values.astype(float)             # 将分类特征转换为独热编码
y = data["Profitable"].values                           # 目标变量（保持一维数组）

# 标准化特征
X, _, _ = normalize(X)

# 对目标变量进行独热编码
y, label_map = one_hot(y)

# 划分数据集
X_train, X_test, y_train, y_test = split_data(X, y)

# ======================
# 2. 网络参数初始化
# ======================
input_dim = X_train.shape[1]    # 输入层维度
hidden_dim = 16                 # 隐藏层神经元数量
output_dim = y_train.shape[1]   # 输出层维度：分类数（二分类）
lr = 0.01                       # 学习率

np.random.seed(42)              # 设置随机种子，确保可复现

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

def softmax(x):

    # Softmax函数：将输出转换为概率分布
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))  # 数值稳定性处理，减去每行的最大值，防止指数溢出
    return exp / np.sum(exp, axis=1, keepdims=True)

# ======================
# 4. 前向传播
# ======================
def forward(X):
    """前向传播：计算预测值"""
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    y_pred = softmax(Z2)
    return y_pred, Z1, A1, Z2

# ======================
# 5. 损失函数（交叉熵）
# ======================
def compute_loss(y_pred, y):
    return -np.mean(np.sum(y * np.log(y_pred + 1e-8), axis=1))  # 防止log(0)

# ======================
# 6. 反向传播
# ======================
def backward(X, y, y_pred, Z1, A1):
    """反向传播：计算参数梯度并更新参数"""
    global W1, b1, W2, b2
    m = X.shape[0]
    
    # 输出层梯度
    dZ2 = (y_pred - y) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    # 隐藏层梯度
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)
    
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
epochs = 500
loss_history = []

print("\n" + "="*60)
print("          分类任务训练过程")
print("="*60)

for epoch in range(epochs):
    y_pred, Z1, A1, Z2 = forward(X_train)
    loss = compute_loss(y_pred, y_train)
    loss_history.append(loss)
    backward(X_train, y_train, y_pred, Z1, A1)
    
    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d}, Loss: {loss:.6f}")

# ======================
# 8. 测试与评估
# ======================
# 计算测试集上的预测结果和准确率
y_test_pred, _, _, _ = forward(X_test)
pred = np.argmax(y_test_pred, axis=1)
true = np.argmax(y_test, axis=1)
accuracy = np.mean(pred == true)

# 计算混淆矩阵
cm = confusion_matrix(true, pred)

print("="*60)
print("          分类任务测试结果")
print("="*60)
print(f"训练集最终损失: {loss_history[-1]:.6f}")
print(f"测试集准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"类别映射: {dict((int(k), v) for k, v in label_map.items())}")
print("\n混淆矩阵:")
print(cm)
print("="*60)