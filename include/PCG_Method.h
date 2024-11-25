#ifndef PCG_METHOD_H
#define PCG_METHOD_H

#include "common_includes.h"
#include "device_functions2.h" // error check functions and cusparse object initialization
#include "preconditioners.h"

int PCG_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner precon);

#endif