#ifndef BICGSTAB_METHOD_H
#define BICGSTAB_METHOD_H

#include "common_includes.h"
#include "device_functions2.h" // error check functions and cusparse object initialization

int BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata);

#endif