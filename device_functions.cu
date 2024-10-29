#include "device_functions.h"
#include <math.h>

void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: %s: %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

void checkCusparseError(cusparseStatus_t err, const char* msg) {
    if (err != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cusparse error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

void checkCublasError(cublasStatus_t err, const char* msg) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cuBLAS error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

__global__ void diagonal_inverse_coo_kernel(int* in_row, int* in_col, double* in_value, double* out_value, int* out_row, int* out_col, int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nonzeros) { // Ensure we don't go out of bounds
        if (in_row[idx] == in_col[idx]) {
            int diag_idx = in_row[idx];    // The diagonal index is the row index (or column, as they are equal for diagonal)
            out_row[diag_idx] = diag_idx;  // Store the diagonal position in out_row
            out_col[diag_idx] = diag_idx;  // Store the diagonal position in out_col
            out_value[diag_idx] = 1/in_value[idx];  // Store the inverted diagonal value directly (D^-1)
            printf("%d %d\n", diag_idx, out_col[diag_idx]);
        }
    }
}

// zeros out upper triangle zeros to create a lower diagonal matrix
__global__ void extractLowerTriangular(int* in_row, int* in_col, double* in_value, int* out_row, int* out_col, double* out_value, int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ int counter; // Declare a shared or global counter to track the next index to write to

    if (threadIdx.x == 0) {
        counter = 0;  // Initialize the counter once per block
    }
    __syncthreads();  // Synchronize to ensure all threads see the initialized counter

    if (idx < nonzeros) { // Ensure we don't go out of bounds
        if (in_row[idx] >= in_col[idx]) {  // Process only lower triangular elements
            // Atomically increment the counter and get the next available index
            int position = atomicAdd(&counter, 1);
            out_row[position] = in_row[idx];  // Store at the next available index
            out_col[position] = in_col[idx];  // Store at the next available index
            out_value[position] = in_value[idx];  // Store the corresponding value
        }
    }
}

// extracts STRICT lower diagonal matrix and diagonal times the sqrt of the diagonal, creating SSOR L-matrix
__global__ void extractSSORlowerTriangle(int* in_row, int* in_col, double* in_value, int* out_row, int* out_col, double* out_value, int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ int counter; // Declare a shared or global counter to track the next index to write to 

    if (threadIdx.x == 0) {
        counter = 0;  // Initialize the counter once per block
    }
    __syncthreads();  // Synchronize to ensure all threads see the initialized counter

    if (idx < nonzeros) { // Ensure we don't go out of bounds
        if (in_row[idx] == in_col[idx]) {
            // Atomically increment the counter and get the next available index
            int position = atomicAdd(&counter, 1);
            out_row[position] = in_row[idx];  // Store at the next available index
            out_col[position] = in_col[idx];  // Store at the next available index
            out_value[position] = sqrt(in_value[idx]);  // Store the inverted diagonal value
        }
        else if (in_row[idx] > in_col[idx]) {
            // Atomically increment the counter and get the next available index
            int position = atomicAdd(&counter, 1);
            out_row[position] = in_row[idx];  // Store at the next available index
            out_col[position] = in_col[idx];  // Store at the next available index
            out_value[position] = in_value[idx];  // Store the lower triangular value
        }
    }
}

// compute s = r + alpha*p scaled vector addition
__global__ void scaledVectorAdd(double* s, const double* r, const double* p, double alpha, int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        s[idx] = r[idx] + alpha * p[idx];
    }
}

// compute p = r - beta * (p - omega*v) scaled vector addition
__global__ void compute_p(double* p, const double* r, const double* v, double beta, double omega, int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
       p[idx] = r[idx] - beta * (p[idx] - omega*v[idx]);
    }
}

// Function to solve L_mat * x = t
void solveSparseTriangularSystem(cusparseHandle_t cusparseHandle,
    cusparseConstSpMatDescr_t L_mat, // Sparse triangular matrix (CSR format)
    cusparseDnMatDescr_t vecX_asMat, // Dense vector for solution
    cusparseDnMatDescr_t vecT_asMat) {  // Dense vector for known right-hand side
              
    double one = 1;

    void* buffer = nullptr;
    size_t bufferSize = 0;

    cusparseSpSMDescr_t spSMDescr;
    cusparseSpSM_createDescr(&spSMDescr);

    cusparseSpSM_bufferSize(
        cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &one,
        L_mat,
        vecT_asMat,
        vecX_asMat,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,
        &bufferSize);

    if (buffer != nullptr) {
        cudaFree(buffer);  // Free existing buffer if it exists
    }
    cudaMalloc(&buffer, bufferSize); // Allocate new buffer

    // Analyze the system (to prepare for the solve)
    cusparseSpSM_analysis(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // Operation on the matrix L (non-transpose)
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // Operation on the vector (non-transpose)
        &one,
        L_mat,
        vecT_asMat,
        vecX_asMat,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,                         // SpSM descriptor created for solve function
        buffer);

    // Solve (L * x = t)
    checkCusparseError(cusparseSpSM_solve(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,    // Operation on the matrix L (non-transpose)
        CUSPARSE_OPERATION_NON_TRANSPOSE,    // Operation on the vector (non-transpose)
        &one,
        L_mat,
        vecT_asMat,
        vecX_asMat,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr),                       // SpSM descriptor passes analysis information to function
        "Solver error");
    cudaDeviceSynchronize();

    // Clean up: free buffer and destroy the descriptor
    cudaFree(buffer);
    cusparseSpSM_destroyDescr(spSMDescr);
}


//void test_triangular_solve(double* testvec, double* residualVector, int vectorSize, cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnMatDescr_t vecZ, cusparseDnMatDescr_t vecRes, cusparseDnMatDescr_t vecTemp_a) {
//    size_t bufferSize = 0; // Declare variables for buffer size and buffer allocation
//    void* buffer = nullptr;
//    double alpha = 1.0; // Initialize alpha for scaling (usually set to 1.0)
//
//    double* temp = (double*)malloc(vectorSize * sizeof(double));
//    // Forward solve: L * a = r
//    // Step 1: Create SpSM descriptor
//    cusparseSpSMDescr_t spSMDescr = NULL;
//    cusparseSpSM_createDescr(&spSMDescr);
//
//    // Step 2: Query buffer size for forward solve (L * a = r)
//    cusparseSpSM_bufferSize(cusparseHandle,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opA
//        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opB (not used in vector case)
//        &alpha,
//        matL, // matrix A
//        vecRes, // matrix B (which is a vector here)
//        vecTemp_a, // matrix C (output)
//        CUDA_R_64F,  // Use the appropriate data type (double precision in this case)
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr,
//        &bufferSize);
//
//    // Step 3: Allocate memory for buffer
//    cudaMalloc(&buffer, bufferSize);
//
//    // Step 4: Perform analysis for forward solve
//    cusparseSpSM_analysis(cusparseHandle,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        &alpha,
//        matL,
//        vecRes,
//        vecTemp_a,
//        CUDA_R_64F,
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr,
//        buffer);
//
//    cudaMemcpy(temp, testvec, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//    printf("ZERO2:\n");
//    for (int i = 0; i < 4; i++) {
//        printf("%d %lf\n", i, temp[i]);
//        //printf("%lf, ", temp[i]);
//    }
//
//    // Step 5: Solve L * a = r (forward solve)
//    cusparseSpSM_solve(cusparseHandle,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        &alpha,
//        matL,
//        vecRes,
//        vecTemp_a,
//        CUDA_R_64F,
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr);
//
//    double* resTemp = (double*)malloc(vectorSize * sizeof(double));
//
//    cudaMemcpy(temp, testvec, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//    cudaMemcpy(resTemp, residualVector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//
//    printf("ZERO:\n");
//    temp[0] = resTemp[0]/ 2954.76498081914;
//    for (int i = 0; i < 4; i++) {
//        printf("%d %lf\n", i, temp[i]);
//        //printf("%lf, ", temp[i]);
//    }
//    printf("MADE IN TEST");
//    //exit(EXIT_SUCCESS);
//    cudaMemcpy(testvec, temp, (vectorSize) * sizeof(double), cudaMemcpyHostToDevice);
//
//
//    // Backward solve: L^T * z = a
//    // Step 6: Query buffer size for backward solve (L^T * z = a)
//    cusparseSpSM_bufferSize(cusparseHandle,
//        CUSPARSE_OPERATION_TRANSPOSE,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opB (not used in vector case)
//        &alpha,
//        matL, // matrix A
//        vecTemp_a,  // matrix B (vector input)
//        vecZ, // matrix C (output)
//        CUDA_R_64F,
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr,
//        &bufferSize);
//
//    // Step 7: Reallocate buffer if necessary (if backward solve needs more memory)
//    cudaFree(buffer);
//    cudaMalloc(&buffer, bufferSize);
//
//    // Step 8: Perform analysis for backward solve
//    cusparseSpSM_analysis(cusparseHandle,
//        CUSPARSE_OPERATION_TRANSPOSE,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        &alpha,
//        matL,
//        vecTemp_a,
//        vecZ,
//        CUDA_R_64F,
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr,
//        buffer);
//
//    // Step 9: Solve L^T * z = a (backward solve)
//    cusparseSpSM_solve(cusparseHandle,
//        CUSPARSE_OPERATION_TRANSPOSE,
//        CUSPARSE_OPERATION_NON_TRANSPOSE,
//        &alpha,
//        matL,
//        vecTemp_a,
//        vecZ,
//        CUDA_R_64F,
//        CUSPARSE_SPSM_ALG_DEFAULT,
//        spSMDescr);
//
//    // Clean up: free buffer and destroy the descriptor
//    cudaFree(buffer);
//    cusparseSpSM_destroyDescr(spSMDescr);
//}

// this function performs a forwards-backwards solve with a lower triangular matrix using SpSV.
void triangular_solve(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnVecDescr_t vecZ, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTemp_a) {
    size_t bufferSize = 0; // Declare variables for buffer size and buffer allocation
    void* buffer = nullptr;
    double alpha = 1.0; // Initialize alpha for scaling (usually set to 1.0)

    // Forward solve: L * a = r
    // Step 1: Create SpSV descriptor
    cusparseSpSVDescr_t spSVDescr = NULL, spSVDescr2 = NULL;
    cusparseSpSV_createDescr(&spSVDescr);
    cusparseSpSV_createDescr(&spSVDescr2);

    // Step 2: Query buffer size for forward solve (L * a = r)
    checkCusparseError(cusparseSpSV_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opA
        &alpha,
        matL, // matrix A
        vecRes, // vector r
        vecTemp_a, // vector a (output)
        CUDA_R_64F,  // Use the appropriate data type (double precision in this case)
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr,
        &bufferSize), "cuSparse Buffer Error");

    // Step 3: Allocate memory for buffer
    cudaMalloc(&buffer, bufferSize);

    // Step 4: Perform analysis for forward solve
    checkCusparseError(cusparseSpSV_analysis(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTemp_a,
        CUDA_R_64F,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr,
        buffer), "cuSparse Analysis Error");

    // Step 5: Solve L * a = r (forward solve)
    checkCusparseError(cusparseSpSV_solve(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTemp_a,
        CUDA_R_64F,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr), "Cusparse Solve Error");

    // Backward solve: L^T * z = a
    // Step 6: Query buffer size for backward solve (L^T * z = a)
    cusparseSpSV_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        &alpha,
        matL, // matrix A
        vecTemp_a,  // vector a (input)
        vecZ, // vector z (output)
        CUDA_R_64F,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr2,
        &bufferSize);

    // Step 7: Reallocate buffer if necessary (if backward solve needs more memory)
    cudaFree(buffer);
    cudaMalloc(&buffer, bufferSize);

    // Step 8: Perform analysis for backward solve
    cusparseSpSV_analysis(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        &alpha,
        matL,
        vecTemp_a,
        vecZ,
        CUDA_R_64F,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr2,
        buffer);

    // Step 9: Solve L^T * z = a (backward solve)
    checkCusparseError(cusparseSpSV_solve(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        &alpha,
        matL,
        vecTemp_a,
        vecZ,
        CUDA_R_64F,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr2), "Cusparse Solve Error");

    // Clean up: free buffer and destroy the descriptor
    cudaFree(buffer);
    cusparseSpSV_destroyDescr(spSVDescr);
    cusparseSpSV_destroyDescr(spSVDescr2);
}


 //this function performs a forwards-backwards solve with a lower triangular matrix. 
void triangular_solve2(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnMatDescr_t vecZ, cusparseDnMatDescr_t vecRes, cusparseDnMatDescr_t vecTemp_a) {
    size_t bufferSize = 0; // Declare variables for buffer size and buffer allocation
    void* buffer = nullptr;
    double alpha = 1.0; // Initialize alpha for scaling (usually set to 1.0)

    // Forward solve: L * a = r
    // Step 1: Create SpSM descriptor
    cusparseSpSMDescr_t spSMDescr = NULL;
    cusparseSpSM_createDescr(&spSMDescr);

    // Step 2: Query buffer size for forward solve (L * a = r)
    cusparseSpSM_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opA
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opB (not used in vector case)
        &alpha,
        matL, // matrix A
        vecRes, // matrix B (which is a vector here)
        vecTemp_a, // matrix C (output)
        CUDA_R_64F,  // Use the appropriate data type (double precision in this case)
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,
        &bufferSize);

    // Step 3: Allocate memory for buffer
    cudaMalloc(&buffer, bufferSize);

    // Step 4: Perform analysis for forward solve
    cusparseSpSM_analysis(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTemp_a,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,
        buffer);

    // Step 5: Solve L * a = r (forward solve)
    cusparseSpSM_solve(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTemp_a,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr);

    // Backward solve: L^T * z = a
    // Step 6: Query buffer size for backward solve (L^T * z = a)
    cusparseSpSM_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opB (not used in vector case)
        &alpha,
        matL, // matrix A
        vecTemp_a,  // matrix B (vector input)
        vecZ, // matrix C (output)
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,
        &bufferSize);

    // Step 7: Reallocate buffer if necessary (if backward solve needs more memory)
    cudaFree(buffer);
    cudaMalloc(&buffer, bufferSize);

    // Step 8: Perform analysis for backward solve
    cusparseSpSM_analysis(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecTemp_a,
        vecZ,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr,
        buffer);

    // Step 9: Solve L^T * z = a (backward solve)
    cusparseSpSM_solve(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecTemp_a,
        vecZ,
        CUDA_R_64F,
        CUSPARSE_SPSM_ALG_DEFAULT,
        spSMDescr);
    
    // Clean up: free buffer and destroy the descriptor
    cudaFree(buffer);
    cusparseSpSM_destroyDescr(spSMDescr);
}

void preconditioner_matrix_malloc(PreconMatrixData *preconMatrixC) {
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_row), preconMatrixC->matrix->nonzeros * sizeof(int)), "Failed to allocate d_matC_row");
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_col), preconMatrixC->matrix->nonzeros * sizeof(int)), "Failed to allocate d_matC_col");
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_value), preconMatrixC->matrix->nonzeros * sizeof(double)), "Failed to allocate d_matC_value");
    checkCudaError(cudaMalloc(&(preconMatrixC->device_matC_csrRowOffsets), (preconMatrixC->matrix->dim+1) * sizeof(int)), "Failed to allocate device_matC_csrRowOffsets");
}

void gpu_memset(FEAData* bulkdata) { // allocates matrix A and b-vector memory on gpu for matrix calculations
    MatrixEntry* matrix = bulkdata->matrix; //local pointer for readability

    // Allocate memory on GPU and store addresses in bulkdata struct
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_row), matrix->nonzeros * sizeof(int)), "Failed to allocate d_mat_row");
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_col), matrix->nonzeros * sizeof(int)), "Failed to allocate d_mat_col");
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_value), matrix->nonzeros * sizeof(double)), "Failed to allocate d_mat_value");
    checkCudaError(cudaMalloc(&(bulkdata->d_bvector), matrix->dim * sizeof(double)), "Failed to allocate xvec_gpu");
    checkCudaError(cudaMalloc(&(bulkdata->device_result_vector), matrix->dim * sizeof(double)), "Failed to allocate device_result_vector");
    checkCudaError(cudaMalloc(&(bulkdata->device_csrRowOffsets), (matrix->dim + 1) * sizeof(int)), "Failed to allocate csrRowOffsets");

    // Copy CPU values to GPU memory
    checkCudaError(cudaMemcpy(bulkdata->d_mat_row, matrix->row, matrix->nonzeros * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to d_mat_row");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_col, matrix->col, matrix->nonzeros * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to d_mat_col");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_value, matrix->value, matrix->nonzeros * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy to d_mat_value");
    checkCudaError(cudaMemcpy(bulkdata->d_bvector, bulkdata->vector->value, matrix->dim * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy to d_bvector");
   
    // Initialize the result vector and CSR offsets to zero
    checkCudaError(cudaMemset(bulkdata->device_result_vector, 0, matrix->dim * sizeof(double)), "Failed to initialize device_result_vector");
    checkCudaError(cudaMemset(bulkdata->device_csrRowOffsets, 0, (matrix->dim + 1) * sizeof(int)), "Failed to initialize csrRowOffsets");

    // Initialize a null vector to copy into later vectors for matrix solves, will be used for initializations as needed
    checkCudaError(cudaMalloc(&(bulkdata->d_xvec), matrix->dim * sizeof(double)), "Failed to allocate d_xvec");
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, matrix->dim * sizeof(double)), "Failed to initialize d_xvec");
}

void initialize_cusparse_descriptors(FEAData* bulkdata, cusparseHandle_t handle, cusparseSpMatDescr_t* matA, cusparseDnVecDescr_t* vecX,
    cusparseDnVecDescr_t* vecY, double alpha, double beta, void** dBuffer, size_t* bufferSize) {
    // Create CSR matrix descriptor
    cusparseCreateCsr(matA,
        bulkdata->matrix->dim,        // Number of rows
        bulkdata->matrix->dim,        // Number of columns
        bulkdata->matrix->nonzeros,   // Number of non-zero elements
        bulkdata->device_csrRowOffsets, // CSR row offsets array
        bulkdata->d_mat_col,          // Column indices array
        bulkdata->d_mat_value,        // Non-zero values array
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_BASE_ZERO,     // 0-based indexing
        CUDA_R_64F);                  // Double-precision values

    // Create input vector descriptor for cuSparse to work with
    cusparseCreateDnVec(vecX,       // vecX becomes cuSparse descriptor name
        bulkdata->matrix->dim,      // Length of vector
        bulkdata->d_bvector,         // Pointer to vector of zeros
        CUDA_R_64F);                // Double-precision values

    // Create output vector descriptor (result vector) for cuSparse to work with
    cusparseCreateDnVec(vecY,         // vecY becomes cuSparse descriptor name
        bulkdata->matrix->dim,        // Length of result vector
        bulkdata->device_result_vector, // Pointer to result vector memory (pre-allocated)
        CUDA_R_64F);                  // Double-precision values

    // buffer calculations
    cusparseSpMV_bufferSize(handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, *matA, *vecX, &beta, *vecY,
        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, // algorithm list: https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmv
        bufferSize);

    // Allocate buffer if necessary
    if (bufferSize > 0) {
        cudaMalloc(dBuffer, *bufferSize);
    }
}