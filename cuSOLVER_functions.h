#ifndef CUSOLVER_FUNCTIONS
#define CUSOLVER_FUNCTIONS

#include "common_includes.h"
#include <cusolverSp.h> // here instead of in common_includes.h as to eliminate linter complaints

void cuSOLVER_cholesky(cusolverSpHandle_t cusolverHandle, FEAData* bulkdata);
void RCM_sort(cusparseHandle_t cusparseHandle, cusolverSpHandle_t cusolverHandle, FEAData* bulkdata, int RCMsave);

#endif
