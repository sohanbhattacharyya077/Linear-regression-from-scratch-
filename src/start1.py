import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#generating training set using normally distributed error
rng=np.random.default_rng(42)
x=np.arange(-10,10,0.1)
noise=rng.normal(0,5,x.size)
y=3*x+5+noise
print(y)

"""plt.scatter(x,y)
plt.show()"""

