
#include <cuda.h>
#include <math.h>

// Forward linéaire
__global__ void linear_forward(float *W, float *x, float *y, int d, int c) {
    int i = threadIdx.x;
    if (i < c) {
        float s = 0.0;
        for (int j = 0; j < d; j++)
            s += W[i*d + j] * x[j];
        y[i] = s;
    }
}

// Softmax + cross entropy
__global__ void softmax_cross_entropy(float *y, int label, int c, float *loss) {
    float sum = 0.0;
    for (int i = 0; i < c; i++)
        sum += expf(y[i]);
    for (int i = 0; i < c; i++)
        y[i] = expf(y[i]) / sum;
    *loss = -logf(y[label]);
}

// Backward 
__global__ void linear_backward(float *W, float *x, float *grad, int d, int c, float lr) {
    int i = threadIdx.x;
    if (i < c) {
        for (int j = 0; j < d; j++) {
            W[i*d + j] -= lr * grad[i] * x[j];
        }
    }
}
