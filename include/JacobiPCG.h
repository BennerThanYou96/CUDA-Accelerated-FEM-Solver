#ifndef JACOBIPCG_H
#define JACOBIPCG_H

#include <cuda_runtime.h>
#include <cusparse.h> // CUDA sparse matrix functions
#include <device_launch_parameters.h> // not necessary but removes red underline from blockID, blockDim, threadIdx
#include <stdlib.h> // malloc, calloc, and free
#include <cublas_v2.h> // basic linear algebra functions
#include <cusolverSp.h> // here instead of in common_includes.h as to eliminate linter complaints
#include <time.h>
#include <math.h>

#include <common_includes.h>

void create_handles_v2(cusparseHandle_t* cusparseHandle, cublasHandle_t* cublasHandle, cusolverSpHandle_t* cusolverHandle);
void destroy_handles_v2(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, cusolverSpHandle_t cusolverHandle);
int JacobiPCG_GPU(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, csr_matrix* matData, double* b_vec, double* x_vec);

#endif