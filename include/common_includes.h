#ifndef COMMON_INCLUDES_H
#define COMMON_INCLUDES_H

#define OUTPUT_DATA

#ifdef OUTPUT_DATA
    #include <stdio.h>
    #include <string.h>
#endif


#include <cuda_runtime.h>
#include <cusparse.h> // CUDA sparse matrix functions
#include <device_launch_parameters.h> // not necessary but removes red underline from blockID, blockDim, threadIdx
#include <stdlib.h> // malloc, calloc, and free
#include <cublas_v2.h> // basic linear algebra functions
#include <cusolverSp.h> // here instead of in common_includes.h as to eliminate linter complaints
#include <time.h>

// for profiling only. Comment out otherwise. Include cudaProfilerStop in main when profiling.
//#include <nvtx3/nvToolsExt.h>
//#include <cuda_profiler_api.h>

typedef struct { // Sparse matrix struct
    int* row;
    int* col;
    double* value;
    int nonzeros;
    int dim;
    int strict_lower_nnz; // holds number of nonzeros in strict lower matrix, used for preconditioners in case of small numerical errors which create unsymmetrical matrix
} MatrixEntry;

typedef struct { // Dense vector struct
    double* value;
} VectorEntry;

typedef struct { // struct to store all necessary information to pass into functions
    MatrixEntry* matrix; 
    VectorEntry* vector;

    // variables abbreviated with d_ are copies of host matrix and vector data
    int* d_mat_row;           // Device pointer for GPU matrix rows
    int* d_mat_col;           // Device pointer for GPU matrix columns
    double* d_mat_value;      // Device pointer for GPU matrix values
    double* d_bvector;   // Device pointer for GPU b-vector
    double* device_result_vector; // Device pointer for result vector
    double* d_xvec; // used in order to initialize vectors to zero, allows less code repetition
    int* device_csrRowOffsets; // Device pointer used for conversion to CSR matrix

    double* host_result_vector; // Host pointer for result vector
} FEAData;

typedef struct { // stores host-side matrix data in COO format and GPU memory pointers
    MatrixEntry* matrix;

    // variables abbreviated with d_ are copies of host matrix data
    int* d_matC_row;           // Device pointer for GPU matrix rows
    int* d_matC_col;           // Device pointer for GPU matrix columns
    double* d_matC_value;      // Device pointer for GPU matrix values
    int* device_matC_csrRowOffsets; // Device pointer used for conversion to CSR matrix
} PreconMatrixData;

enum Preconditioner { // preconditioner enumerator for switch cases
    JACOBI,
    SSOR
};

#endif