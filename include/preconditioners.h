#ifndef PRECONDITIONERS_H
#define PRECONDITIONERS_H

#include "common_includes.h"
#include "device_functions2.h" // error check functions and cusparse object initialization

// Sort COO matrix entries before passing to CSR
void sortCOOMatrix(cusparseHandle_t cusparseHandle, int rows, int cols, int nnz, int* d_cooRow, int* d_cooCol, double* d_cooVal);

// Preconditioners
void jacobi_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL);
void SSOR_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL);


void sortCOOMatrixWithThrust(int rows, int cols, int nnz, int* d_cooRow, int* d_cooCol, double* d_cooVal);
#endif