
#include <cuda.h>

// Pooling moyen (extension question 4)
__global__ void avg_pool(float *x, float *y, int n) {
    int i = threadIdx.x;
    if (i < n/2)
        y[i] = 0.5f * (x[2*i] + x[2*i+1]);
}
