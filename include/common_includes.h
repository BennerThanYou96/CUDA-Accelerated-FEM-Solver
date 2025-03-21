#ifndef COMMON_INCLUDES_H
#define COMMON_INCLUDES_H

//#define CMD
//#define OUTPUT_DATA
//#define PROFILING
//#define LARGE_PROFILING
//#define SINGLE_PRECISION

#ifdef OUTPUT_DATA
    #include <stdio.h>
    #include <string.h>
#endif
#ifdef PROFILING
    #include <nvtx3/nvToolsExt.h>
    #include <cuda_profiler_api.h>
#endif

#include <cuda_runtime.h>
#include <cusparse.h> // CUDA sparse matrix functions
#include <device_launch_parameters.h> // not necessary but removes red underline from blockID, blockDim, threadIdx
#include <stdlib.h> // malloc, calloc, and free
#include <cublas_v2.h> // basic linear algebra functions
#include <cusolverSp.h> // here instead of in common_includes.h as to eliminate linter complaints
#include <time.h>

#ifndef int32
typedef signed int int32;
#endif
#ifndef real64
typedef double real64;
#endif

#ifdef SINGLE_PRECISION
typedef float real;
#define CUDA_PRECISION CUDA_R_32F
#define e_norm cublasSnrm2_v2
#define dotProduct cublasSdot
#define cublasAXPY cublasSaxpy
#else
typedef double real;
#define CUDA_PRECISION CUDA_R_64F
#define e_norm cublasDnrm2_v2
#define dotProduct cublasDdot
#define cublasAXPY cublasDaxpy
#endif

typedef struct { // used to convert code-internal definitions to Tom Theisen's struct for simplified JacobiPCG Code.
    int32 n1;
    int32 n2;
    int32 nnz;
    int32* col_index;
    int32* row_ptr;
    real64* value;
}csr_matrix;

typedef struct { // Sparse matrix struct
    int* row;
    int* col;
    real* value;
    int nonzeros;
    int dim;
    int strict_lower_nnz; // holds number of nonzeros in strict lower matrix, used for preconditioners in case of small numerical errors which create unsymmetrical matrix
} MatrixEntry;

typedef struct { // Dense vector struct
    real* value;
} VectorEntry;

typedef struct { // struct to store all necessary information to pass into functions
    MatrixEntry* matrix; 
    VectorEntry* vector;

    // variables abbreviated with d_ are copies of host matrix and vector data
    int* d_mat_row;           // Device pointer for GPU matrix rows
    int* d_mat_col;           // Device pointer for GPU matrix columns
    real* d_mat_value;      // Device pointer for GPU matrix values
    real* d_bvector;   // Device pointer for GPU b-vector
    real* device_result_vector; // Device pointer for result vector
    real* d_xvec; // used in order to initialize vectors to zero, allows less code repetition
    int* device_csrRowOffsets; // Device pointer used for conversion to CSR matrix

    real* host_result_vector; // Host pointer for result vector
} FEAData;

typedef struct { // stores host-side matrix data in COO format and GPU memory pointers
    MatrixEntry* matrix;

    // variables abbreviated with d_ are copies of host matrix data
    int* d_matC_row;           // Device pointer for GPU matrix rows
    int* d_matC_col;           // Device pointer for GPU matrix columns
    real* d_matC_value;      // Device pointer for GPU matrix values
    int* device_matC_csrRowOffsets; // Device pointer used for conversion to CSR matrix
} PreconMatrixData;

enum Preconditioner { // preconditioner enumerator for switch cases
    JACOBI,
    SSOR
};

#endif