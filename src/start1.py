import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#generating training set using normally distributed error
rng=np.random.default_rng(42)
x=np.arange(-10,10,0.5)
noise=rng.normal(0,5,x.size)
y=3*x+5+noise
#print(y)

plt.scatter(x,y)


w=0; b=0 #initializing parameters
ym=w*x+b

# MSE as cost function
def J(y_data, y_pred):  # didnt need to use parameters, but  just for  reusability
    return np.mean((y_pred-y_data)**2)/2

#print(J(y,ym))

# Computing partials
def Grad(x_data, y_data, y_pred):   # could take T(general cost func as input, but we needed to find the partials)
    Jw=np.sum((y_pred-y_data)*x_data)
    Jb=np.sum((y_pred-y_data))
    return Jb, Jw

print(Grad(x,y,ym))
learning_rate=0.001

def Grad_desc(learning_rate, iterations, x_data, y_data):  # putting all iterations here
    global b, w    # could also take w and b for parameters for reusability
    for i in range(iterations):
        Jb, Jw= Grad(x_data, y_data, w*x+b)
        b-=learning_rate * Jb
        w-=learning_rate * Jw
    return np.array([b,w])    

print(Grad_desc(learning_rate, 100, x, y))
b,w=Grad_desc(learning_rate, 100, x, y)
print("w=", w, " and b=", b)
print("Minimum MSE value:", J(y,w*x+b))

plt.plot(x,w*x+b, color="orange")  # plotting model's prediction

# Comparing with sklearn
from sklearn.linear_model import LinearRegression
X = x.reshape(-1, 1)
model = LinearRegression()
model.fit(X, y)
ws=model.coef_[0]
bs=model.intercept_
print("---SKL data---")
print("w=", model.coef_[0], " and b=", model.intercept_)

plt.plot(x,ws*x+bs, color="green")
plt.grid()
plt.show()