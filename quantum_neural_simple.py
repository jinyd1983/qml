import pennylane as qml
# 关键：使用 PennyLane 的 NumPy 而不是普通 NumPy
from pennylane import numpy as np

# 超简单量子分类器


#创建量子设备
#"default.qubit"使用PennyLane内置的量子模拟器（不是真实量子计算机）
#wires=1：创建1个量子比特的量子系统

dev = qml.device("default.qubit", wires=1)

#第6-7行：定义量子神经网络函数
#@qml.qnode(dev)：装饰器，表明这个函数将在量子设备上运行
#simple_qnn：量子神经网络函数，接受输入数据x和权重参数w

@qml.qnode(dev)

def simple_qnn(x, w):

    #第8行：第一个量子门操作
    #RY：绕Y轴的旋转门，用于编码数据和执行变换
    #x * w[0]：将输入数据与第一个权重相乘作为旋转角度
    #wires=0：在第一个（也是唯一一个）量子比特上操作
    
    qml.RY(x * w[0], wires=0)  # 数据编码 + 参数化旋转
    
    #第9行：第二个量子门操作
    #另一个Y旋转，使用第二个权重参数w[1]作为角度
    #这增加了模型的表达能力
    
    qml.RY(w[1], wires=0)      # 可训练参数
    
    #第10行：量子测量和返回
    #qml.expval(qml.PauliZ(0))：测量Pauli-Z算子的期望值
    #这会将量子态转换为经典数值输出（范围在-1到1之间）

    return qml.expval(qml.PauliZ(0))

# 训练数据：学习 y = sin(x)
X_train = np.array([0, 1])
y_train = np.array([0, 1])
weights = np.array([0.5, 0.5], requires_grad=True)  # 现在这个应该能工作了

# 训练循环
opt = qml.GradientDescentOptimizer(0.1)
for epoch in range(50):
    def cost(w):
        return sum((simple_qnn(x, w) - y) ** 2 for x, y in zip(X_train, y_train))
    weights = opt.step(cost, weights)

print("训练完成！")
print(f"测试输入 0.5: {simple_qnn(0.5, weights):.3f}")
