# 反向传播底层原理

# 一、为什么需要反向传播？

神经网络训练，本质上是在做一件事：

```text
让模型输出越来越接近真实答案
```

问题在于：

```text
模型参数很多
```

例如：

* 一个简单 MLP：

  * 几万参数
* CNN：

  * 几百万参数
* LLM：

  * 几百亿参数

那么问题来了：

```text
每一个参数应该增加还是减少？
```

这就是：

# 反向传播

解决的问题。

---

# 二、导数到底是什么？

很多人学反向传播困难，不是因为神经网络。

而是：

```text
没有真正理解导数
```

---

## 1. 导数本质

导数：

$$
\frac{dy}{dx}
$$

真正含义：

```text
x 变化一点点
y 会变化多少
```

本质：

# “敏感度”

---

例如：

$$
y=x^2
$$

导数：

$$
\frac{dy}{dx}=2x
$$

---

假设：

$$
x=3
$$

则：

$$
\frac{dy}{dx}=6
$$

意思：

```text
x 每增加一点
y 大约增加 6 倍那么多
```

---

# 三、梯度是什么？

神经网络不是一个变量。

而是：

```text
很多变量
```

例如：

$$
L(w_1,w_2,w_3,\dots)
$$

损失函数依赖很多参数。

---

## 1. 梯度本质

梯度：

$$
\nabla L
$$

其实就是：

$$
\left(
\frac{\partial L}{\partial w_1},
\frac{\partial L}{\partial w_2},
\dots
\right)
$$

意思：

```text
每个参数对损失的影响程度
```

---

# 四、为什么梯度能指导学习？

假设：

$$
\frac{\partial L}{\partial w}=100
$$

说明：

```text
w 稍微变化
loss 就剧烈变化
```

说明：

```text
这个参数非常重要
```

---

如果：

$$
\frac{\partial L}{\partial w}>0
$$

说明：

```text
w 增大会让 loss 增大
```

所以：

```text
应该减小 w
```

---

如果：

$$
\frac{\partial L}{\partial w}<0
$$

说明：

```text
w 增大会让 loss 减小
```

所以：

```text
应该增大 w
```

---

于是：

# 梯度下降

诞生：

$$
W=W-\alpha \frac{\partial L}{\partial W}
$$

其中：

* ( \alpha )：学习率

---

# 五、神经网络真正困难在哪里？

问题：

神经网络不是：

$$
y=x^2
$$

这种简单函数。

而是：

# 深层复合函数

例如：

$$
L=f(g(h(x)))
$$

甚至：

```text
几百层嵌套
```

---

# 六、链式法则（核心）

反向传播本质：

# 链式法则

---

例如：

$$
y=f(u)
$$

$$
u=g(x)
$$

那么：

$$
\frac{dy}{dx}
=============

\frac{dy}{du}
\cdot
\frac{du}{dx}
$$

---

## 物理意义

变化传播：

```text
x → u → y
```

即：

```text
x 改变
导致 u 改变
最终导致 y 改变
```

所以：

```text
总影响
=
每一步影响相乘
```

---

# 七、神经网络本质就是巨大复合函数

例如两层网络：

## 前向传播

第一层：

$$
Z_1=XW_1+b_1
$$

第二层：

$$
A_1=\text{ReLU}(Z_1)
$$

第三层：

$$
Z_2=A_1W_2+b_2
$$

第四层：

$$
\hat y=\text{Softmax}(Z_2)
$$

第五层：

$$
L=\text{CrossEntropy}(\hat y,y)
$$

---

你会发现：

```text
loss 依赖于所有参数
```

并且：

```text
是层层嵌套关系
```

---

# 八、反向传播真正做的事

目标：

计算：

$$
\frac{\partial L}{\partial W_1}
$$

问题：

loss 没有直接依赖 (W_1)。

而是：

```text
W1 → Z1 → A1 → Z2 → ŷ → L
```

因此必须：

# 一层层传递影响

---

于是：

$$
\frac{\partial L}{\partial W_1}
===============================

\frac{\partial L}{\partial Z_1}
\cdot
\frac{\partial Z_1}{\partial W_1}
$$

而：

$$
\frac{\partial L}{\partial Z_1}
===============================

\frac{\partial L}{\partial A_1}
\cdot
\frac{\partial A_1}{\partial Z_1}
$$

继续展开：

$$
\frac{\partial L}{\partial A_1}
===============================

\frac{\partial L}{\partial Z_2}
\cdot
\frac{\partial Z_2}{\partial A_1}
$$

---

# 九、为什么叫“误差传播”？

输出层先知道：

```text
自己错了多少
```

即：

$$
dZ_2=\hat y-y
$$

然后：

```text
输出层把错误告诉上一层
```

上一层：

```text
根据这个错误调整自己
```

继续：

```text
再告诉更前面的层
```

于是：

```text
误差一路向前传递
```

---

# 十、从计算图理解

现代深度学习：

本质是：

# 计算图

例如：

```text
x --×w--> z --relu--> a --loss--> L
```

每个节点：

* 保存前向值
* 保存局部导数

---

反向传播时：

```text
从 loss 开始
反向走图
```

不断应用：

# 链式法则

---

# 十一、局部梯度 × 上游梯度

这是反向传播真正核心。

---

假设：

$$
z=xy
$$

则：

$$
\frac{\partial z}{\partial x}=y
$$

---

如果：

后面还有：

$$
L=f(z)
$$

则：

$$
\frac{\partial L}{\partial x}
=============================

\frac{\partial L}{\partial z}
\cdot
\frac{\partial z}{\partial x}
$$

即：

# $$

\frac{\partial L}{\partial z}\cdot y
$$

---

这里：

## 上游梯度

$$
\frac{\partial L}{\partial z}
$$

表示：

```text
后面传来的影响
```

---

## 局部梯度

$$
\frac{\partial z}{\partial x}
$$

表示：

```text
当前节点自己的影响
```

---

两者相乘：

```text
得到总影响
```

---

# 十二、为什么反向传播效率高？

如果不用反向传播：

```text
每个参数都单独求导
```

复杂度：

```text
指数级
```

---

而反向传播：

利用：

```text
动态规划 + 链式法则
```

复用中间梯度。

复杂度：

```text
与前向传播同数量级
```

这也是深度学习真正能成功的原因。

---

# 十三、自动求导

现代框架：

* PyTorch
* TensorFlow
* JAX

本质：

都是：

# 自动微分系统

---

PyTorch：

会自动记录：

```text
计算图
```

例如：

```python
z = x * y
a = relu(z)
loss = ...
```

PyTorch知道：

```text
谁依赖谁
```

于是：

```python
loss.backward()
```

就能自动：

```text
反向遍历计算图
```

求所有梯度。

---

# 十四、从宏观理解反向传播

整个神经网络训练：

---

## 前向传播

回答：

```text
当前参数下
模型预测是什么？
```

---

## 损失函数

回答：

```text
模型错多少？
```

---

## 反向传播

回答：

```text
每个参数对错误负责多少？
```

---

## 梯度下降

回答：

```text
参数应该怎么改？
```

---

# 十五、最终本质

反向传播本质上是：

# 利用链式法则

把：

```text
输出误差
```

逐层分解为：

```text
每个参数的责任
```

从而实现：

```text
整个网络的自动学习
```
