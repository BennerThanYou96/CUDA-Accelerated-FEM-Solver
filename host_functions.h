#ifndef HOST_HEADER_H
#define HOST_HEADER_H

#include "common_includes.h"

int calcCUDAcores(cudaDeviceProp devProp);
void printDeviceInfo(void);
void print_mat_vec(MatrixEntry* matrix, VectorEntry* vector);
void freeFEAdataStruct(FEAData* bulkdata);

#endif