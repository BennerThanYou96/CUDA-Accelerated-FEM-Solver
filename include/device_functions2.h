#ifndef DEVICE_HEADER2_H
#define DEVICE_HEADER2_H

#include "common_includes.h"
#include <math.h>

#define CUDA_BLOCK_SIZE 1024 // 1024 is max block size for a CUDA operation

// Preconditioner kernels
__global__ void diagonal_inverse_coo_kernel(const int* in_row, const int* in_col, const double* in_value, double* out_value, int* out_row, int* out_col, const int nonzeros);
__global__ void SSOR_diagonal(const int* in_row, const int* in_col, const double* in_value, int* out_row, int* out_col, double* out_value, const int nonzeros);
__global__ void SSOR_strict_lower(const int* in_row, const int* in_col, const double* in_value, int* out_row, int* out_col, double* out_value, const int nonzeros);

// Method kernels
__global__ void scaledVectorAdd(double* s, const double* r, const double* p, const double alpha, const int vectorSize);
__global__ void compute_p(double* p, const double* r, const double* v, const double beta, const double omega, const int vectorSize);
__global__ void Jacobi_Solve(double* z, const double* jacobi_values, const double* r, const int vectorSize);

__global__ void inPlace_scaledConstant_VectorAdd(double* x, const double* p, const double alpha, const int vectorSize);
__global__ void inPlace_scaledVectorAdd(double* p, const double* z, const double beta, const int vectorSize);

// euclidean norm wrapper function
void euclideanNorm(dim3 gridSize, dim3 blockSize, double* vector, double* d_result, double* computedNorm, int vectorSize);
void dotProduct(dim3 gridSize, dim3 blockSize, double* vector1, double* vector2, double* d_result, double* h_result, int vectorSize);

// error check functions
void checkCudaError(cudaError_t err, const char* msg);
void checkCusparseError(cusparseStatus_t err, const char* msg);
void checkCublasError(cublasStatus_t err, const char* msg);
void resetGlobalCounter(); // reset Global Counter

// linear algebra operations
void solveSparseTriangularSystem(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t L_mat, cusparseDnVecDescr_t vecX, cusparseDnVecDescr_t vecT, cusparseSpSVDescr_t spSVDescr);
void create_triangular_solve_descriptors(cusparseHandle_t cusparseHandle, cusparseSpSVDescr_t spSVforward, size_t bufferSize_forward, void** b_forward, cusparseSpSVDescr_t spSVbackward,
    size_t bufferSize_backward, void** b_backward, cusparseSpMatDescr_t matL, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTempA, cusparseDnVecDescr_t vecZ);
void triangular_solve(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnVecDescr_t vecZ, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTemp_a,
    cusparseSpSVDescr_t spSVforward, cusparseSpSVDescr_t spSVbackward);

// memory and descriptor operations
void gpu_memset(FEAData* bulkdata); // allocate gpu memory for standard matrix A and b-vector used in all methods
void preconditioner_matrix_malloc(PreconMatrixData* preconMatrixC); // allocate memory, but not yet setting values in preperation for C-matrix creation
void initialize_cusparse_descriptors(FEAData* bulkdata, cusparseHandle_t handle, cusparseSpMatDescr_t* matA, cusparseDnVecDescr_t* vecX,
    cusparseDnVecDescr_t* vecY, double alpha, double beta, void** dBuffer, size_t* bufferSize);
void printGPUMemoryUsage();

//debug functions
void printDeviceArray_double(double* array, int arraySize, int limit);
void printDeviceArray_int(int* array, int arraySize, int limit);
void printMatData(int* row, int* col, double* value, int arraySize, int limit);
void saveConvergenceValuesToFile(const char* filename, const double* convergence, const double* times, size_t iterations);

#endif