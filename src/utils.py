import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# =============== 标准化 ===============
def normalize(X):
    """Z-score标准化: 将数据转化为均值为0, 标准差为1的分布"""
    mean = np.mean(X, axis=0)                   # 计算每列的均值
    std = np.std(X, axis=0) + 1e-8              # 计算每列的标准差，加1e-8防止除以0
    return (X - mean) / std, mean, std          # 返回标准化后的数据以及均值和标准差

# =============== One-hot编码 ===============
def one_hot(y):
    """将标签转换为one-hot编码"""
    # 确保y是一维数组
    y = np.ravel(y)
    
    classes = np.unique(y)     # 获取所有唯一标签
    class_to_index = {c: i for i, c in enumerate(classes)}   # 创建类别映射字典
    y_idx = np.array([class_to_index[i] for i in y])         # 将原始标签转换为索引
    
    onehot = np.zeros((len(y), len(classes)))     # 初始化one-hot编码矩阵
    onehot[np.arange(len(y)), y_idx] = 1          # 将索引位置的元素设为1
    return onehot, class_to_index                 # 返回one-hot编码矩阵和类别映射字典

# =============== 数据划分 ===============
def split_data(X, y, test_size=0.2):
    """划分训练集和测试集"""
    return train_test_split(X, y, test_size=test_size, random_state=42)

# =============== 计算R²分数 ===============
def r2_score(y_true, y_pred):
    """计算R²决定系数"""
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    return 1 - (ss_res / (ss_tot + 1e-8))

# =============== 计算混淆矩阵 ===============
def confusion_matrix(y_true, y_pred):
    """计算混淆矩阵"""
    n_classes = len(np.unique(y_true))
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for i in range(len(y_true)):
        cm[y_true[i], y_pred[i]] += 1
    return cm