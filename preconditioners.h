#ifndef PRECONDITIONERS_H
#define PRECONDITIONERS_H

#include "common_includes.h"
#include "device_functions.h" // error check functions and cusparse object initialization

void jacobi_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL);
void SSOR_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL);

#endif