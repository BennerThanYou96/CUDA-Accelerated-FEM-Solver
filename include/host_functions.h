#ifndef HOST_HEADER_H
#define HOST_HEADER_H

#include "common_includes.h"

int calcCUDAcores(cudaDeviceProp devProp);
void printDeviceInfo(void);
void print_mat_vec(MatrixEntry* matrix, VectorEntry* vector);
void freeFEAdataStruct(FEAData* bulkdata);

void create_handles(cusparseHandle_t* cusparseHandle, cublasHandle_t* cublasHandle, cusolverSpHandle_t* cusolverHandle);
void destroy_handles(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, cusolverSpHandle_t cusolverHandle);

#endif