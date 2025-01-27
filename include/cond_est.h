#ifndef COND_EST
#define COND_EST

#include "common_includes.h"
#include <PCG_Method.h>
#include "device_functions2.h" // error check functions and cusparse object initialization

double condest(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata);

#endif