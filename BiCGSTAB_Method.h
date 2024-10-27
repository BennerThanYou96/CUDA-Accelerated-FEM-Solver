#ifndef BICGSTAB_METHOD_H
#define BICGSTAB_METHOD_H

#include "common_includes.h"
#include "device_functions.h" // error check functions and cusparse object initialization

void BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata);

#endif