#ifndef CG_METHOD_H
#define CG_METHOD_H

#include "common_includes.h"
#include "device_functions.h" // error check functions and cusparse object initialization

void CG_method(cusparseHandle_t handle, cublasHandle_t cublashandle, FEAData* bulkdata);

#endif