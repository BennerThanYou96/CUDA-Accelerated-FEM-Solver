#include <device_functions2.h>

__device__ int globalCounter = 0; // Declare globalCounter as a device variable

void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: %s: %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

void checkCusparseError(cusparseStatus_t err, const char* msg) {
    if (err != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cuparse error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

void checkCublasError(cublasStatus_t err, const char* msg) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cuBLAS error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

void resetGlobalCounter() {
    int zero = 0;
    checkCudaError(cudaMemcpyToSymbol(globalCounter, &zero, sizeof(int)), "error 1");
    printf("Global device counter reset\n");
}

__global__ void diagonal_inverse_coo_kernel(const int* __restrict__ in_row, const int* __restrict__ in_col, const real* __restrict__ in_value, real* __restrict__ out_value, int* __restrict__ out_row, int* __restrict__ out_col, const int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nonzeros) { // Ensure we don't go out of bounds
        if (in_row[idx] == in_col[idx]) {
            int diag_idx = in_row[idx];   // The diagonal index is the row index (or column, as they are equal for diagonal)
            out_row[diag_idx] = diag_idx; // Store the diagonal position in out_row
            out_col[diag_idx] = diag_idx; // Store the diagonal position in out_col
            out_value[diag_idx] = 1/in_value[idx]; // Store the inverted diagonal value directly (D^-1)
        }
    }
}

// extracts SSOR diagonal matrix
__global__ void SSOR_diagonal(const int* in_row, const int* in_col, const real* in_value, int* out_row, int* out_col, real* out_value, const int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nonzeros) { // Ensure we don't go out of bounds of MatrixA nonzeros (values) array
        if (in_row[idx] == in_col[idx]) {
            atomicAdd(&globalCounter, 1); // increment atomic add for using 
            int diag_idx = in_row[idx];   // The diagonal index is the row index (or column, as they are equal for diagonal)
            out_row[diag_idx] = diag_idx; // Store the diagonal position in out_row
            out_col[diag_idx] = diag_idx; // Store the diagonal position in out_col
            out_value[diag_idx] = sqrt(in_value[idx]); // Store the SSOR diagonal value (see derivation of L_mat split)
        }
    }
}

// extracts SSOR strict lower triangular matrix based off of diagonal entries
__global__ void SSOR_strict_lower(const int* in_row, const int* in_col, const real* in_value, int* out_row, int* out_col, real* out_value, const int nonzeros) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nonzeros) { // Ensure we don't go out of bounds of MatrixA nonzeros (values) array
        if (in_row[idx] > in_col[idx]) {
            int position = atomicAdd(&globalCounter, 1); // Atomically increment the counter and get the next available index
            int diag_entry_position = in_col[idx];
            out_row[position] = in_row[idx]; // Store at the next available index
            out_col[position] = in_col[idx]; // Store at the next available index
            out_value[position] = in_value[idx]/out_value[diag_entry_position]; // each entry is multiplied by the value of the main diagonal entry above it.
        }
    }
}

__global__ void euclideanNorm_kernel(real* __restrict__ input_vector, real* result, int nonzeros) {
    __shared__ real partial_sum[CUDA_BLOCK_SIZE];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    real local_sum = 0.0;
    for (int i = idx; i < nonzeros; i += blockDim.x * gridDim.x) {
        local_sum += input_vector[i] * input_vector[i];
    }
    partial_sum[threadIdx.x] = local_sum;

    __syncthreads();

    // Reduce partial sums within the block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            partial_sum[threadIdx.x] += partial_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write block results to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, partial_sum[0]);
    }
}

// wrapper function for euclidean norm execution
void euclideanNorm(dim3 gridSize, dim3 blockSize, real* vector, real* d_result, real* computedNorm, int vectorSize) {
    cudaMemset(d_result, 0, sizeof(real)); // reset global variable
    euclideanNorm_kernel <<< gridSize, blockSize >>> (vector, d_result, vectorSize);
    cudaMemcpy(computedNorm, d_result, sizeof(real), cudaMemcpyDeviceToHost); // copy device result to host
    *computedNorm = sqrt(*computedNorm);
}

// Kernel to compute the dot product using partial sums NOT USED, MUCH SLOWER THAN NVIDIA IMPLEMENTATION
__global__ void dotProduct_kernel(const real* __restrict__ a, const real* __restrict__ b, real* result, int vectorSize) {
    // Shared memory for partial sums
    extern __shared__ real sharedSum[CUDA_BLOCK_SIZE];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    // Initialize shared memory for this thread
    sharedSum[tid] = 0.0;

    // Accumulate dot product locally in shared memory
    if (idx < vectorSize) {
        sharedSum[tid] = a[idx] * b[idx];
    }

    // Synchronize threads in the block
    __syncthreads();

    // Perform reduction in shared memory to compute partial sum
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            sharedSum[tid] += sharedSum[tid + stride];
        }
        __syncthreads();
    }

    // The first thread in the block writes the partial sum to global memory
    if (tid == 0) {
        atomicAdd(result, sharedSum[0]);
    }
}

// wrapper function for dotProduct execution NOT USED, MUCH SLOWER THAN NVIDIA IMPLEMENTATION
void dotProduct(dim3 gridSize, dim3 blockSize, real* vector1, real* vector2, real* d_result, real* h_result, int vectorSize) {
    cudaMemset(d_result, 0, sizeof(real)); // reset global variable
    dotProduct_kernel <<< gridSize, blockSize >>> (vector1, vector2, d_result, vectorSize);
    cudaMemcpy(h_result, d_result, sizeof(real), cudaMemcpyDeviceToHost); // copy device result to host
}

// NOT USED
__global__ void inPlace_scaledConstant_VectorAdd(real* __restrict__ x, const real* __restrict__ p, const real alpha, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        x[idx] = x[idx] + alpha * p[idx];
    }
}

// compute p_k+1 = z + beta*p_k
__global__ void inPlace_scaledVectorAdd(real* __restrict__ p, const real* __restrict__ z, const real beta, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        p[idx] = z[idx] + beta * p[idx];
    }
}

// compute s = r + alpha*p scaled vector addition
__global__ void scaledVectorAdd(real* __restrict__ s, const real* __restrict__ r, const real* __restrict__ p, const real alpha, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        s[idx] = r[idx] + alpha * p[idx];
    }
}

// compute p = r - beta * (p - omega*v) scaled vector addition
__global__ void compute_p(real* __restrict__ p, const real* __restrict__ r, const real* __restrict__ v, const real beta, const real omega, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
       p[idx] = r[idx] + beta * (p[idx] - omega*v[idx]);
    }
}

// compute p = r - beta * (p - omega*v) scaled vector addition
__global__ void Jacobi_Solve(real* __restrict__ z, const real* __restrict__ jacobi_values, const real* __restrict__ r, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        z[idx] = r[idx] * jacobi_values[idx];
    }
}

// Function to solve L_mat * x = t
void solveSparseTriangularSystem(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t L_mat, cusparseDnVecDescr_t vecKS, cusparseDnVecDescr_t vecS, cusparseSpSVDescr_t spSVDescr) {
    real alpha = 1.0;

    checkCusparseError(cusparseSpSV_solve(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        L_mat,
        vecS,
        vecKS,
        CUDA_PRECISION,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVDescr), "Cusparse Solve Error");
}

void create_triangular_solve_descriptors(cusparseHandle_t cusparseHandle, cusparseSpSVDescr_t spSVforward, size_t bufferSize_forward, void** b_forward, cusparseSpSVDescr_t spSVbackward,
    size_t bufferSize_backward, void** b_backward, cusparseSpMatDescr_t matL, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTempA, cusparseDnVecDescr_t vecZ) {

    real alpha = 1.0;
    // Perform analysis for forward solve
    checkCusparseError(cusparseSpSV_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,  // opA
        &alpha,
        matL,
        vecRes, // vector r (input)
        vecTempA, // vector a (output)
        CUDA_PRECISION,  // Use the appropriate data type (real precision in this case)
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVforward,
        &bufferSize_forward), "cuSparse Buffer Error");
    
    // Allocate memory for buffer
    checkCudaError(cudaMalloc(b_forward, bufferSize_forward), "Failed to allocate forward buffer");
    
    // Perform analysis for forward solve
    checkCusparseError(cusparseSpSV_analysis(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTempA,
        CUDA_PRECISION,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVforward,
        *b_forward), "Forwards analysis error");

    // Step 2: Buffer size and analysis for backward solve (L^T * z = a)
    checkCusparseError(cusparseSpSV_bufferSize(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,  // opA
        &alpha,
        matL,
        vecTempA, // vector a (input)
        vecZ, // vector z (output)
        CUDA_PRECISION,  // Use the appropriate data type (real precision in this case)
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVbackward,
        &bufferSize_backward), "cuSparse Buffer Error");

    // Allocate memory for buffer
    checkCudaError(cudaMalloc(b_backward, bufferSize_backward), "Failed to allocate backward buffer");

    // Perform analysis for backward solve
    checkCusparseError(cusparseSpSV_analysis(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        &alpha,
        matL,
        vecTempA,
        vecZ,
        CUDA_PRECISION,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVbackward,
        *b_backward), "Backwards analysis error");
}

// this function performs a forwards-backwards solve with a lower triangular matrix using SpSV function set.
void triangular_solve(cusparseHandle_t cusparseHandle, cusparseConstSpMatDescr_t matL, cusparseDnVecDescr_t vecZ, cusparseDnVecDescr_t vecRes, cusparseDnVecDescr_t vecTemp_a,
    cusparseSpSVDescr_t spSVforward, cusparseSpSVDescr_t spSVbackward) {
    real alpha = 1.0; // Initialize alpha for scaling (usually set to 1.0)

    // Step 1: Solve L * a = r (forward solve)
    checkCusparseError(cusparseSpSV_solve(cusparseHandle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matL,
        vecRes,
        vecTemp_a,
        CUDA_PRECISION,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVforward), "Cusparse Solve Error");

    // Step 2: Solve L^T * z = a (backward solve)
    checkCusparseError(cusparseSpSV_solve(cusparseHandle,
        CUSPARSE_OPERATION_TRANSPOSE,
        &alpha,
        matL,
        vecTemp_a,
        vecZ,
        CUDA_PRECISION,
        CUSPARSE_SPSV_ALG_DEFAULT,
        spSVbackward), "Cusparse Solve Error");
}

void preconditioner_matrix_malloc(PreconMatrixData *preconMatrixC) {
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_row), preconMatrixC->matrix->nonzeros * sizeof(int)), "Failed to allocate d_matC_row");
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_col), preconMatrixC->matrix->nonzeros * sizeof(int)), "Failed to allocate d_matC_col");
    checkCudaError(cudaMalloc(&(preconMatrixC->d_matC_value), preconMatrixC->matrix->nonzeros * sizeof(real)), "Failed to allocate d_matC_value");
    checkCudaError(cudaMalloc(&(preconMatrixC->device_matC_csrRowOffsets), (preconMatrixC->matrix->dim+1) * sizeof(int)), "Failed to allocate device_matC_csrRowOffsets");
}

void gpu_memset(FEAData* bulkdata) { // allocates matrix A and b-vector memory on gpu for matrix calculations
    MatrixEntry* matrix = bulkdata->matrix; //local pointer for readability

    // Allocate memory on GPU and store addresses in bulkdata struct
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_row), matrix->nonzeros * sizeof(int)), "Failed to allocate d_mat_row");
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_col), matrix->nonzeros * sizeof(int)), "Failed to allocate d_mat_col");
    checkCudaError(cudaMalloc(&(bulkdata->d_mat_value), matrix->nonzeros * sizeof(real)), "Failed to allocate d_mat_value");
    checkCudaError(cudaMalloc(&(bulkdata->d_bvector), matrix->dim * sizeof(real)), "Failed to allocate xvec_gpu");
    checkCudaError(cudaMalloc(&(bulkdata->device_result_vector), matrix->dim * sizeof(real)), "Failed to allocate device_result_vector");
    checkCudaError(cudaMalloc(&(bulkdata->device_csrRowOffsets), (matrix->dim + 1) * sizeof(int)), "Failed to allocate csrRowOffsets");

    // Copy CPU values to GPU memory
    checkCudaError(cudaMemcpy(bulkdata->d_mat_row, matrix->row, matrix->nonzeros * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to d_mat_row");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_col, matrix->col, matrix->nonzeros * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to d_mat_col");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_value, matrix->value, matrix->nonzeros * sizeof(real), cudaMemcpyHostToDevice), "Failed to copy to d_mat_value");
    checkCudaError(cudaMemcpy(bulkdata->d_bvector, bulkdata->vector->value, matrix->dim * sizeof(real), cudaMemcpyHostToDevice), "Failed to copy to d_bvector");

    // Initialize the result vector and CSR offsets to zero
    checkCudaError(cudaMemset(bulkdata->device_result_vector, 0, matrix->dim * sizeof(real)), "Failed to initialize device_result_vector");
    checkCudaError(cudaMemset(bulkdata->device_csrRowOffsets, 0, (matrix->dim + 1) * sizeof(int)), "Failed to initialize csrRowOffsets");

    // Initialize a null vector to copy into later vectors for matrix solves, will be used for initializations as needed
    checkCudaError(cudaMalloc(&(bulkdata->d_xvec), matrix->dim * sizeof(real)), "Failed to allocate d_xvec");
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, matrix->dim * sizeof(real)), "Failed to initialize d_xvec");
}

void initialize_cusparse_descriptors(FEAData* bulkdata, cusparseHandle_t handle, cusparseSpMatDescr_t* matA, cusparseDnVecDescr_t* vecX,
    cusparseDnVecDescr_t* vecY, real alpha, real beta, void** dBuffer, size_t* bufferSize) {
    // Create CSR matrix descriptor

#ifdef SINGLE_PRECISION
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
        CUDA_R_32F);                  // precision values of type 32 or 64 bit

    // Create input vector descriptor for cuSparse to work with
    cusparseCreateDnVec(vecX,       // vecX becomes cuSparse descriptor name
        bulkdata->matrix->dim,      // Length of vector
        bulkdata->d_bvector,         // Pointer to vector of zeros
        CUDA_R_32F);                // precision values of type 32 or 64 bit

    // Create output vector descriptor (result vector) for cuSparse to work with
    cusparseCreateDnVec(vecY,         // vecY becomes cuSparse descriptor name
        bulkdata->matrix->dim,        // Length of result vector
        bulkdata->device_result_vector, // Pointer to result vector memory (pre-allocated)
        CUDA_R_32F);                  // precision values of type 32 or 64 bit

    // buffer calculations
    cusparseSpMV_bufferSize(handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, *matA, *vecX, &beta, *vecY,
        CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, // algorithm list: https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmv
        bufferSize);
#endif


#ifndef SINGLE_PRECISION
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
        CUDA_PRECISION);                  // precision values of type 32 or 64 bit

    // Create input vector descriptor for cuSparse to work with
    cusparseCreateDnVec(vecX,       // vecX becomes cuSparse descriptor name
        bulkdata->matrix->dim,      // Length of vector
        bulkdata->d_bvector,         // Pointer to vector of zeros
        CUDA_PRECISION);                // precision values of type 32 or 64 bit

    // Create output vector descriptor (result vector) for cuSparse to work with
    cusparseCreateDnVec(vecY,         // vecY becomes cuSparse descriptor name
        bulkdata->matrix->dim,        // Length of result vector
        bulkdata->device_result_vector, // Pointer to result vector memory (pre-allocated)
        CUDA_PRECISION);                  // precision values of type 32 or 64 bit

    // buffer calculations
    cusparseSpMV_bufferSize(handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, *matA, *vecX, &beta, *vecY,
        CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, // algorithm list: https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmv
        bufferSize);
#endif

    // Allocate buffer if necessary
    if (bufferSize > 0) {
        cudaMalloc(dBuffer, *bufferSize);
    }
}

void printGPUMemoryUsage() {
    size_t freeMem, totalMem;
    cudaMemGetInfo(&freeMem, &totalMem);

    size_t usedMem = totalMem - freeMem;
    printf("\nGPU Memory Usage:\n");
    printf("  Total Memory: %.2f MB\n", totalMem / (1024.0 * 1024.0));
    printf("  Free Memory: %.2f MB\n", freeMem / (1024.0 * 1024.0));
    printf("  Used Memory: %.2f MB\n\n", usedMem / (1024.0 * 1024.0));
}

// debug functions
void printDeviceArray_real(real* array, int arraySize, int limit) {
    real* temp = (real*)malloc(arraySize * sizeof(real));
    cudaMemcpy(temp, array, arraySize * sizeof(real), cudaMemcpyDeviceToHost);
    printf("\n");
    for (int i = 0; i < limit; i++) {
        printf("%f\n", temp[i]);
    }
    printf("\n");
}

void printDeviceArray_int(int* array, int arraySize, int limit) {
    int* temp = (int*)malloc(arraySize * sizeof(int));
    cudaMemcpy(temp, array, arraySize * sizeof(int), cudaMemcpyDeviceToHost);
    printf("\n");
    for (int i = 0; i < limit; i++) {
        printf("%d\n", temp[i]);
    }
    printf("\n");
}

void printMatData(int* row, int* col, real* value, int arraySize, int limit) {
    int* rows = (int*)malloc(arraySize * sizeof(int));
    int* cols = (int*)malloc(arraySize * sizeof(int));
    real* values = (real*)malloc(arraySize * sizeof(real));
    cudaMemcpy(rows, row, arraySize * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cols, col, arraySize * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(values, value, arraySize * sizeof(real), cudaMemcpyDeviceToHost);
    printf("\n");
    for (int i = 0; i < limit; i++) {
        printf("%d %d %d\n", rows[i], cols[i], values[i]);
    }
    printf("\n");
}

// defined here, as this is the only file which all methods include
void saveConvergenceValuesToFile(const char* filename, const real* convergence, const real* times, size_t iterations) {
    // Open the file for writing
    FILE* file = fopen(filename, "w");
    if (file == NULL) {
        perror("Error opening file");
        return;
    }

    // Write the values to the file
    for (size_t i = 0; i < iterations; ++i) {
        fprintf(file, "%.15f %.15f\n", convergence[i], times[i]);
    }

    // Close the file
    fclose(file);
    printf("\nConvergence values saved to %s\n", filename);
}

void saveConvergenceVariablesToFile(const char* filename, const real* convergence, const real* times, size_t iterations) {

}