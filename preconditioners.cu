#include "preconditioners.h"

__device__ int globalCounter = 0; // Declare globalCounter as a device variable

void jacobi_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL) {
    // L-matrix initialization
    MatrixEntry* matrixA = bulkdata->matrix; // local pointer for readability of input matrix A, this is host-side data
    MatrixEntry* matrixL_host = L_matrix->matrix; // local pointer for readability
    // allocate memory for the rows, cols, and values arrays, jacobi matrix is just main diagonal matrix

    int L_mat_nonzeros = matrixA->dim; // jacobi preconditioner is just inverse of main diagonal values, meaning nonzeros = degrees of freedom of matrix
    matrixL_host->row = (int*)malloc(L_mat_nonzeros * sizeof(int));
    matrixL_host->col = (int*)malloc(L_mat_nonzeros * sizeof(int));
    matrixL_host->value = (double*)malloc(L_mat_nonzeros * sizeof(double));
    matrixL_host->nonzeros = matrixA->dim; // main diagonal, therefore dim = nonzeros
    matrixL_host->dim = matrixA->dim;

    preconditioner_matrix_malloc(L_matrix); // Initialize preconMatrixC device-side memory
    
    // CUDA kernel configuation parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((matrixA->nonzeros + blockSize.x - 1) / blockSize.x);
    printf("Beginning diagonal matrix extraction\n");
    diagonal_inverse_coo_kernel <<< gridSize, blockSize >>> (bulkdata->d_mat_row, bulkdata->d_mat_col, bulkdata->d_mat_value, L_matrix->d_matC_value, L_matrix->d_matC_row, L_matrix->d_matC_col, matrixA->nonzeros);
    cudaDeviceSynchronize();
    printf("Diagonal matrix extracted\n");

    checkCusparseError(cusparseXcoo2csr(cusparseHandle, L_matrix->d_matC_row, matrixL_host->nonzeros, matrixL_host->dim, L_matrix->device_matC_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
    checkCusparseError(cusparseCreateCsr(matL,
        L_matrix->matrix->dim,        // Number of rows
        L_matrix->matrix->dim,        // Number of columns
        L_mat_nonzeros,   // Number of non-zero elements
        L_matrix->device_matC_csrRowOffsets, // CSR row offsets array
        L_matrix->d_matC_col,          // Column indices array
        L_matrix->d_matC_value,        // Non-zero values array
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_BASE_ZERO,     // 0-based indexing
        CUDA_R_64F),                  // Double-precision values
        "failed to create matL descriptor");
}

void SSOR_preconditioner(cusparseHandle_t cusparseHandle, FEAData* bulkdata, PreconMatrixData* L_matrix, cusparseSpMatDescr_t* matL) {
    // L-matrix initialization
    MatrixEntry* matrixA = bulkdata->matrix; // local pointer for readability of input matrix A, this is host-side data
    MatrixEntry* matrixL_host = L_matrix->matrix; // local pointer for readability
    int* d_globalCounter; // 

    cudaGetSymbolAddress((void**)&d_globalCounter, &globalCounter); // Retrieve the address of the device variable
    cudaMemset(d_globalCounter, 0, sizeof(int)); // Initialize globalCounter to zero

    // allocate memory for the rows, cols, and values arrays
    int L_mat_nonzeros = (matrixA->nonzeros + matrixA->dim) / 2;
    matrixL_host->row = (int*)malloc(L_mat_nonzeros * sizeof(int));
    matrixL_host->col = (int*)malloc(L_mat_nonzeros * sizeof(int));
    matrixL_host->value = (double*)malloc(L_mat_nonzeros * sizeof(double));
    matrixL_host->nonzeros = L_mat_nonzeros;
    matrixL_host->dim = matrixA->dim;

    preconditioner_matrix_malloc(L_matrix); // Initialize preconMatrixC device-side memory

    // CUDA kernel configuation parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((matrixA->nonzeros + blockSize.x - 1) / blockSize.x);

    printf("Beginning lower triangular matrix extraction\n");
    extractSSORlowerTriangle <<< gridSize, blockSize >>> (bulkdata->d_mat_row, bulkdata->d_mat_col, bulkdata->d_mat_value,
        L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value, matrixA->nonzeros, d_globalCounter);
    cudaDeviceSynchronize();
    printf("Lower triangular matrix extracted\n");

    cusparseXcoo2csr(cusparseHandle, L_matrix->d_matC_row, matrixL_host->nonzeros, matrixL_host->dim, L_matrix->device_matC_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO); // convert COO matrix to CSR
    

    int* temp = (int*)malloc((L_matrix->matrix->dim + 1) * sizeof(int));
    int* temp2 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    int* temp3 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    checkCudaError(cudaMemcpy(temp, L_matrix->device_matC_csrRowOffsets, (L_matrix->matrix->dim + 1) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 1");
    checkCudaError(cudaMemcpy(temp2, L_matrix->d_matC_row, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 2");
    checkCudaError(cudaMemcpy(temp3, L_matrix->d_matC_col, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 3");

    printf("CSR TEST FOR GIT: %d %d\n", matrixA->nonzeros, L_mat_nonzeros);
    for (int i = L_mat_nonzeros; i > L_mat_nonzeros - 10; i--) {
        printf("%d %d %d        NONZEROS: %d    DIM: %d\n", temp[1], temp2[i - 1], temp3[i - 1], matrixL_host->nonzeros, matrixL_host->dim);
    }
    printf("%d %d %d STUFF PRINT\n", temp[0], temp2[0], temp3[0]);
    printf("CSR TEST COMPLETE\n");
    exit(EXIT_SUCCESS);
    

    checkCusparseError(cusparseCreateCsr(matL,
        L_matrix->matrix->dim,        // Number of rows
        L_matrix->matrix->dim,        // Number of columns
        L_mat_nonzeros,   // Number of non-zero elements
        L_matrix->device_matC_csrRowOffsets, // CSR row offsets array
        L_matrix->d_matC_col,          // Column indices array
        L_matrix->d_matC_value,        // Non-zero values array
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_32I,           // 32-bit index type
        CUSPARSE_INDEX_BASE_ZERO,     // 0-based indexing
        CUDA_R_64F),                  // Double-precision values
        "failed to create matL descriptor");
}