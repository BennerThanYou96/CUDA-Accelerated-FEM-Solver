#ifndef PRECONDITIONED_BICGSTAB_METHOD_H
#define PRECONDITIONED_BICGSTAB_METHOD_H

#include "common_includes.h"
#include "device_functions2.h" // error check functions and cusparse object initialization
#include "preconditioners.h"

int Preconditioned_BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType);

#endif