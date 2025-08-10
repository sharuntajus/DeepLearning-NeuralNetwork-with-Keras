import numpy as np
import matplotlib.pyplot as plt

# --- Activation Functions and Their Derivatives ---

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return np.where(z > 0, 1, 0)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2


# --- Plot Sigmoid and ReLU ---

z1 = np.linspace(-10, 10, 400)

plt.figure(figsize=(12, 6))

# Sigmoid plot
plt.subplot(1, 2, 1)
plt.plot(z1, sigmoid(z1), label='Sigmoid Activation', color='b')
plt.plot(z1, sigmoid_derivative(z1), label="Sigmoid Derivative", color='r', linestyle='--')
plt.title('Sigmoid Activation & Derivative')
plt.xlabel('Input Value (z)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# ReLU plot
plt.subplot(1, 2, 2)
plt.plot(z1, relu(z1), label='ReLU Activation', color='g')
plt.plot(z1, relu_derivative(z1), label="ReLU Derivative", color='r', linestyle='--')
plt.title('ReLU Activation & Derivative')
plt.xlabel('Input Value (z)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# --- Plot tanh and ReLU Again (Smaller Range) ---

z2 = np.linspace(-5, 5, 100)

relu_act = relu(z2)
relu_grad = relu_derivative(z2)

tanh_act = tanh(z2)
tanh_grad = tanh_derivative(z2)

plt.figure(figsize=(12, 6))

# ReLU
plt.subplot(1, 2, 1)
plt.plot(z2, relu_act, label='ReLU Activation', color='g')
plt.plot(z2, relu_grad, label='ReLU Derivative', color='r', linestyle='--')
plt.title('ReLU Activation & Derivative')
plt.xlabel('Input Value (z)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# tanh
plt.subplot(1, 2, 2)
plt.plot(z2, tanh_act, label='tanh Activation', color='b')
plt.plot(z2, tanh_grad, label='tanh Derivative', color='r', linestyle='--')
plt.title('tanh Activation & Derivative')
plt.xlabel('Input Value (z)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
