import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#generating training set using normally distributed error
rng=np.random.default_rng(42)
x=np.arange(-10,10,0.5)
noise=rng.normal(0,5,x.size)
y=3*x+5+noise
#print(y)

"""plt.scatter(x,y)
plt.show()"""

w=0; b=0 #initializing parameters
ym=w*x+b

# MSE as cost function
def J(y_data, y_pred):  # didnt need to use parameters, but  just for  reusability
    return np.sum((y_pred-y_data)**2)/2

print(J(y,ym))

# Computing partials
def Grad(x_data, y_data, y_pred):   # could take T(general cost func as input, but we needed to find the partials)
    Jw=np.sum((y_data-y_pred)*x_data)
    Jb=np.sum((y_data-y_pred))
    return np.array(Jb, Jw)

print(Grad(x,y,ym))
learning_rate=0.01

def Grad_desc(learning_rate, iterations, x_data, y_data, y_pred=None):  # putting all iterations here
    if y_pred is None:
        y_pred=w*x+b
    global b, w    # could also take w and b for parameters for reusability
    for i in range(iterations):
        Jb, Jw= Grad(x_data, y_data, y_pred)
        b-=learning_rate * Jb
        w-=learning_rate * Jw
        y_pred=w*x+b
    