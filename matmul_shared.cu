
#include <cuda.h>
#define TILE 16

__global__ void matmul_shared(float *A, float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0;

    for (int k = 0; k < N / TILE; k++) {
        As[threadIdx.y][threadIdx.x] = A[row*N + k*TILE + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(k*TILE + threadIdx.y)*N + col];
        __syncthreads();
        for (int n = 0; n < TILE; n++)
            sum += As[threadIdx.y][n] * Bs[n][threadIdx.x];
        __syncthreads();
    }
    C[row*N + col] = sum;
}
