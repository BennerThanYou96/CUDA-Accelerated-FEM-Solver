#include <JacobiPCG.h>
#define CUDA_BLOCK_SIZE 1024

void create_handles_v2(cusparseHandle_t* cusparseHandle, cublasHandle_t* cublasHandle) {
    cublasCreate(cublasHandle);
    cusparseCreate(cusparseHandle);
}

void destroy_handles_v2(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle) {
    cublasDestroy(cublasHandle);
    cusparseDestroy(cusparseHandle);
}

static void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: %s: %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

static void checkCusparseError(cusparseStatus_t err, const char* msg) {
    if (err != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cuSPARSE error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

static void checkCublasError(cublasStatus_t err, const char* msg) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "Error: %s: cuBLAS error code %d\n", msg, err);
        exit(EXIT_FAILURE);
    }
}

__global__ void diagonal_inverse_csr_kernel(const int numRows, const int* rowPtr, const int* __restrict__ colIdx, const double* __restrict__ values, double* diag) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < numRows) {
        // Iterate over the row range in CSR format
        int row_start = rowPtr[row];
        int row_end = rowPtr[row+1];
        for (int j = row_start; j < row_end; j++) {
            if (colIdx[j] == row) {  // Found diagonal element
                diag[row] = 1/values[j];
                return;
            }
        }
    }
}

// compute p_k+1 = z + beta*p_k
__global__ void inPlace_scaledVectorAdd_v2(double* __restrict__ p, const double* __restrict__ z, const double beta, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        p[idx] = z[idx] + beta * p[idx];
    }
}

// M * z = b -> z_n = M^-1_n *  b_n (for the simple nature of the Jacobi Preconditioner)
__global__ void Jacobi_Solve_v2(double* __restrict__ z, const double* __restrict__ jacobi_values, const double* __restrict__ r, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        z[idx] = r[idx] * jacobi_values[idx];
    }
}

// compute r = b - A*x scaled vector subtraction (A*x is passed in as a vector)
__global__ void scaledVectorSubtract(double* __restrict__ r, const double* __restrict__ b, const double* __restrict__ ax, const int vectorSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vectorSize) {
        r[idx] = b[idx] - ax[idx];
    }
}

int JacobiPCG_GPU(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, csr_matrix* matData, double* b_vec, double* x_vec) { // matrix A, right-hand side vector b, solution vector x
    int vectorSize = matData->n1; // save size of vector for CUDA, cusparse and cublas functions. Comes up often.
    int iteration = 0, itermax = 100000, iteration_print = 1000;
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    printf("\n------begin Jacobi PCG solver------\n");

    // create cuSparse variables, these are essentially copies of our matrix/vector data used for cuSparse functions
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecP;
    cusparseDnVecDescr_t vecX;
    cusparseDnVecDescr_t vec_MatA_P_desc;
    cusparseDnVecDescr_t vec_MatA_X_desc;
    cusparseDnVecDescr_t vecZ; // vecZ needed for PCG
    cusparseDnVecDescr_t vecRes; // Dense matrix format needed for forward backwards solve function (cusparseSpSM_solve)

    double computedNorm, convergenceTolerance = 1e-9, b_norm; // Variable to hold the computed norm of the residual vector
    double* residualVector; // save a vector to the GPU to calculate residuals quickly with cublas
    double* matA_p_vector, *matA_x_vector, *p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    double alpha, beta, neg_alpha; 
    double* z_vector; // M * z = r
    double alpha_numerator, alpha_denominator, beta_numerator;
    double* jacobiVector; // create vector for jacobi preconditioner vector on GPU
    double* d_xvec, *d_bvec; // create variables for GPU vectors
    int* CUDA_row_ptr, * CUDA_col_index; // array pointers for GPU matrix data
    double* CUDA_value; // array pointers for GPU matrix data

    checkCudaError(cudaMalloc(&jacobiVector, vectorSize * sizeof(double)), "Failed to allocate jacobiVector");
    checkCudaError(cudaMalloc(&d_xvec, vectorSize * sizeof(double)), "Failed to allocate d_xvec");
    checkCudaError(cudaMalloc(&d_bvec, vectorSize * sizeof(double)), "Failed to allocate d_bvec");
    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate residualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector");
    checkCudaError(cudaMalloc(&matA_x_vector, vectorSize * sizeof(double)), "Failed to allocate matA_x_vector");
    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(double)), "Failed to allocate z_vector");
    checkCudaError(cudaMalloc(&CUDA_row_ptr, (vectorSize+1) * sizeof(int)), "Failed to allocate CUDA_row_ptr");
    checkCudaError(cudaMalloc(&CUDA_col_index, matData->nnz * sizeof(int)), "Failed to allocate CUDA_col_index");
    checkCudaError(cudaMalloc(&CUDA_value, matData->nnz * sizeof(double)), "Failed to allocate CUDA_value");

    checkCudaError(cudaMemcpy(d_xvec, x_vec, vectorSize * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy x-vector input to GPU");
    checkCudaError(cudaMemcpy(d_bvec, b_vec, vectorSize * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy b-vector input to GPU");
    checkCudaError(cudaMemcpy(CUDA_row_ptr, matData->row_ptr, (vectorSize + 1) * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to CUDA_row_ptr");
    checkCudaError(cudaMemcpy(CUDA_col_index, matData->col_index, matData->nnz * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy to CUDA_col_index");
    checkCudaError(cudaMemcpy(CUDA_value, matData->value, matData->nnz * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy to CUDA_value");
    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // intermediate variable, initialize to 0 for first call
    checkCudaError(cudaMemset(matA_x_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_x_vector"); // intermediate variable, initialize to 0 for first call
    checkCusparseError(cusparseCreateDnVec(&vecX, vectorSize, d_xvec, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, vectorSize, matA_p_vector, CUDA_R_64F), "matA_p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_X_desc, vectorSize, matA_x_vector, CUDA_R_64F), "matA_x_vector descriptor fail");

    // Create matrix descriptor
    cusparseCreateCsr(&matA,
        matData->n1,                // Number of rows
        matData->n2,                // Number of columns
        matData->nnz,               // Number of non-zero elements
        CUDA_row_ptr,               // CSR row offsets array
        CUDA_col_index,             // Column indices array
        CUDA_value,                 // Non-zero values array
        CUSPARSE_INDEX_32I,         // 32-bit index type
        CUSPARSE_INDEX_32I,         // 32-bit index type
        CUSPARSE_INDEX_BASE_ZERO,   // 0-based indexing
        CUDA_R_64F);                // precision values of type 32 or 64 bit

    // determine and allocate buffer for matrix-vector operations
    cusparseSpMV_bufferSize(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecX, &cs_beta, vec_MatA_P_desc,
        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize); // CUSPARSE_SPMV_CSR_ALG2 should produce deterministic results. Algorithm list: https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmv
    if (bufferSize > 0) {
        cudaMalloc(&dBuffer, bufferSize);
    }

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    // calculate r_0 = b-A*x_0
    checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecX, &cs_beta, vec_MatA_X_desc, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "vecX mat-vec multiplication failed");
    scaledVectorSubtract <<< gridSize, blockSize >>> (residualVector, d_bvec, matA_x_vector, vectorSize);

    // Extract Jacobi preconditioning matrix (vector) and solve for z-vector
    diagonal_inverse_csr_kernel <<< gridSize, blockSize >>> (vectorSize, CUDA_row_ptr, CUDA_col_index, CUDA_value, jacobiVector);
    Jacobi_Solve_v2 <<< gridSize, blockSize >>> (z_vector, jacobiVector, residualVector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
    
    checkCudaError(cudaMemcpy(p_vector, z_vector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // z_vector must be calculated before copying data to p_vector
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecZ, vectorSize, z_vector, CUDA_R_64F), "vecZ descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecRes, vectorSize, residualVector, CUDA_R_64F), "vecRes descriptor fail");

    cublasDnrm2_v2(cublasHandle, vectorSize, residualVector, 1, &b_norm); // calculate euclidean norm of the input b-vector

    while (1) {
        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &alpha_numerator); // alpha_numerator = r^T * z
        // alpha_denominator  = p^T * A * p, calculated in two steps
        //step 1, A * p = matA_p_vector:
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "vecP mat-vec multiplication failed");
        //step 2, p^T * matA_p_vector
        cublasDdot(cublasHandle, vectorSize, p_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();

        alpha = alpha_numerator / alpha_denominator;
        neg_alpha = -alpha; // set alpha negative to account for r_k+1 = r_k - alpha*A*p_k

        cublasDaxpy(cublasHandle, vectorSize, &alpha, p_vector, 1, d_xvec, 1); // calculate x_k+1, null_vec becomes xvec for this operation

        cublasDaxpy(cublasHandle, vectorSize, &neg_alpha, matA_p_vector, 1, residualVector, 1); // calculate r_k+1

        // Compute the L2 (Lebesgue, Euclidean) norm of the residual vector and compare to that of the input b-vector
        cublasDnrm2_v2(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // euclidean norm
        // Check convergence and break if threshold met, iterations exceeded, or divergence is detected
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("\nConvergence achieved with norm: %.15f after %d iterations\n", computedNorm, iteration);
            break; // break out of while loop
        }
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            return -1;
        }
        if (iteration % iteration_print == 0) {
            printf("Iteration: %d   Norm: %f\n", iteration, (computedNorm / b_norm));
        }
        if (isnan(computedNorm)) {
            printf("Error: Norm is NaN!\n");
            return -1;
        }

        Jacobi_Solve_v2 <<< gridSize, blockSize >>> (z_vector, jacobiVector, residualVector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel

        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_numerator); // beta_numerator = r_k+1^T * r_k+1
        cudaDeviceSynchronize();
        beta = beta_numerator / alpha_numerator; // alpha_numerator = beta_denominator, we can skip a calculation and an assignment by using alpha_numerator directly

        //calculate p_k+1 = r_k+1 - beta*p_k
        inPlace_scaledVectorAdd_v2 <<< gridSize, blockSize >>> (p_vector, z_vector, beta, vectorSize);
        iteration++; // count iterations to prevent endless loop
    }
    checkCudaError(cudaMemcpy(x_vec, d_xvec, vectorSize * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to result output vector");

    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vec_MatA_P_desc);
    cusparseDestroyDnVec(vec_MatA_X_desc);
    cusparseDestroyDnVec(vecZ);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecRes);

    // free temporary buffers
    cudaFree(dBuffer);
    cudaFree(d_xvec);
    cudaFree(d_bvec);
    cudaFree(jacobiVector);
    cudaFree(CUDA_row_ptr);
    cudaFree(CUDA_col_index);
    cudaFree(CUDA_value);
    cudaFree(residualVector);
    cudaFree(p_vector);
    cudaFree(matA_p_vector);
    cudaFree(matA_x_vector);
    cudaFree(z_vector);

    printf("\n------end Jacobi PCG solver------\n");
    return iteration;
}