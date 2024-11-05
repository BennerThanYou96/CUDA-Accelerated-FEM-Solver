#ifndef DEVICE_HEADER_H
#define DEVICE_HEADER_H

#include "common_includes.h"
#include <math.h>

#define CUDA_BLOCK_SIZE 1024 // 1024 is max block size for a CUDA operation

// Preconditioner kernels
__global__ void diagonal_inverse_coo_kernel(int* in_row, int* in_col, double* in_value, double* out_value, int* out_row, int* out_col, int nonzeros);
__global__ void SSOR_diagonal(int* in_row, int* in_col, double* in_value, int* out_row, int* out_col, double* out_value, int nonzeros);
__global__ void SSOR_strict_lower(int* in_row, int* in_col, double* in_value, int* out_row, int* out_col, double* out_value, int nonzeros);

// Method kernels
__global__ void scaledVectorAdd(double* s, const double* r, const double* p, double alpha, int vectorSize);
__global__ void compute_p(double* p, const double* r, const double* v, double beta, double omega, int vectorSize);

// error check functions
void checkCudaError(cudaError_t err, const char* msg);
void checkCusparseError(cusparseStatus_t err, const char* msg);
void checkCublasError(cublasStatus_t err, const char* msg);
void resetGlobalCounter(); // reset Global Counter

// linear algebra operations
void solveSparseTriangularSystem(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t L_mat, cusparseDnVecDescr_t vecX, cusparseDnVecDescr_t vecT);
void create_triangular_solve_descriptors(cusparseHandle_t cusparseHandle, cusparseSpSVDescr_t spSVforward, size_t bufferSize_forward, void* b_forward, cusparseSpSVDescr_t spSVbackward,
    size_t bufferSize_backward, void* b_backward, cusparseSpMatDescr_t matL, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTempA, cusparseDnVecDescr_t vecZ);
void triangular_solve(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnVecDescr_t vecZ, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTemp_a,
    cusparseSpSVDescr_t spSVforward, cusparseSpSVDescr_t spSVbackward);

// memory and descriptor operations
void gpu_memset(FEAData* bulkdata); // allocate gpu memory for standard matrix A and b-vector used in all methods
void preconditioner_matrix_malloc(PreconMatrixData* preconMatrixC); // allocate memory, but not yet setting values in preperation for C-matrix creation
void initialize_cusparse_descriptors(FEAData* bulkdata, cusparseHandle_t handle, cusparseSpMatDescr_t* matA, cusparseDnVecDescr_t* vecX,
    cusparseDnVecDescr_t* vecY, double alpha, double beta, void** dBuffer, size_t* bufferSize);

#endif