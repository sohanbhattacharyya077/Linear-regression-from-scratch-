import numpy as np
import pandas as pd

df=pd.read_csv("dataset/Fish.csv")
# x: l1, l2, l3, h, b; y:w(weight)

# Extracting parameters
y=df["Weight"].values
X=df[["Length1", "Length2", "Length3", "Height", "Width"]].values
# each row is one training set, ie data of 1 fish

m,n=X.shape
print(m,n) # 159 5
X=np.concatenate((np.ones((m,1)), X), axis=1)  # taking x0=1, for general sum wixi

w=np.zeros(n+1)    # taking bias as w[0]
y_pred=X @ w  #  hypothesis function evaluated at X values of training set

#  MSE as cost function
def J(X_data, y_data, w):    # not just make a variable J to make a general cost function
    return np.dot(X_data@w-y_data, X_data@w-y_data)/(2*len(y_data))
print(J(X,y,w))

def GradJ(X_data, y_data, w):  #computiing gradient
    Xt=np.transpose(X_data)
    D=Xt @ (X_data@w - y_data)
    return D/len(y_data)
#g=GradJ(X,y,w)
#print(g)

alpha=0.01
itn=100
def grad_desc(learning_rate, iterations, X_data, y_data, w):
    for i in range(iterations):
        w-= learning_rate * GradJ(X_data, y_data, w)
    return w    

w=grad_desc(alpha, itn, X, y, w)
print(w)

