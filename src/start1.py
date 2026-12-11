import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#generating training set using normally distributed error
rng=np.random.default_rng(42)
x=np.arange(-10,10,0.5)
noise=rng.normal(0,5,x.size)
y=3*x+5+noise
#print(y)

fig, axes=plt.subplots(1,2, figsize=(12,5))
axes[0].scatter(x, y)
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")
axes[0].grid(True)
axes[0].plot(x, 3*x+5, color="red", label="noiseless line (y=3x+5)")

w=0; b=0 #initializing parameters
ym=w*x+b
m=len(x)

# MSE as cost function
def J(y_data, y_pred):  # didnt need to use parameters, but  just for  reusability
    return np.mean((y_pred-y_data)**2)/2

#print(J(y,ym))

# Computing partials
def Grad(x_data, y_data, y_pred):   # could take T(general cost func as input, but we needed to find the partials)
    Jw=np.sum((y_pred-y_data)*x_data)
    Jb=np.sum((y_pred-y_data))
    return Jb/m, Jw/m

print(Grad(x,y,ym))
learning_rate=0.001

def Grad_desc(learning_rate, iterations, x_data, y_data):  # putting all iterations here
    global b, w    # could also take w and b for parameters for reusability
    for i in range(iterations):
        Jb, Jw= Grad(x_data, y_data, w*x+b)
        b-=learning_rate * Jb
        w-=learning_rate * Jw
    return np.array([b,w])    

print(Grad_desc(learning_rate, 1000, x, y))
b,w=Grad_desc(learning_rate, 1000, x, y)
print("w=", w, " and b=", b)
print("Minimum MSE value:", J(y,w*x+b))

axes[0].plot(x,w*x+b, color="orange", label="Model Predicton")  # plotting model's prediction
axes[0].set_title("Our Model's prediction")
axes[0].legend()

# Comparing with sklearn
from sklearn.linear_model import LinearRegression
X = x.reshape(-1, 1)
model = LinearRegression()
model.fit(X, y)
ws=model.coef_[0]
bs=model.intercept_
print("---SKL data---")
print("w=", model.coef_[0], " and b=", model.intercept_)

axes[1].scatter(x, y)
axes[1].plot(x, 3*x+5, color="red", label="noiseless line (y=3x+5)")

axes[1].plot(x,ws*x+bs, color="green", label="skl prediction")
axes[1].legend()
axes[1].set_title("sklearn's prediction")
axes[1].set_xlabel("X")
axes[1].set_ylabel("Y")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("results/Lin_reg1_output.png", bbox_inches="tight")
plt.show()

