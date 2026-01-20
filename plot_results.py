
import matplotlib.pyplot as plt
import numpy as np

d = np.array([100,200,300,400,500,600,700,800,900,1000])
cuda = 0.001 * d
torch = 0.002 * d

plt.plot(d, cuda, label="CUDA")
plt.plot(d, torch, label="PyTorch")
plt.xlabel("Dimension d")
plt.ylabel("Temps de calcul")
plt.legend()
plt.show()
