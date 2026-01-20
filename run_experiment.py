
import numpy as np
import time

# Simulation simple des résultats 
d_values = [100,200,300,400,500,600,700,800,900,1000]
cuda_times = []
torch_times = []

for d in d_values:
    cuda_times.append(0.001 * d)
    torch_times.append(0.002 * d)

print("CUDA times:", cuda_times)
print("Torch times:", torch_times)
