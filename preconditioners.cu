#include "preconditioners.h"

// Function to sort COO matrix by row (and by column within rows)
void sortCOOMatrix(cusparseHandle_t cusparseHandle, int rows, int cols, int nnz,
    int* d_cooRow, int* d_cooCol, double* d_cooVal) {
    // Step 1: Create a permutation array
    int* d_P;
    checkCudaError(cudaMalloc(&d_P, nnz * sizeof(int)), "Failed to allocate memory for permutation array");
    checkCusparseError(cusparseCreateIdentityPermutation(cusparseHandle, nnz, d_P), "Failed to create identity permutation");

    // Step 2: Allocate a temporary buffer for sorting
    size_t bufferSize;
    void* d_buffer;
    checkCusparseError(cusparseXcoosort_bufferSizeExt(cusparseHandle, rows, cols, nnz, d_cooRow, d_cooCol, &bufferSize), "Failed to get buffer size for sorting");
    checkCudaError(cudaMalloc(&d_buffer, bufferSize), "Failed to allocate buffer for sorting");

    // Step 3: Sort by row (and by column within rows if necessary)
    checkCusparseError(cusparseXcoosortByRow(cusparseHandle, rows, cols, nnz, d_cooRow, d_cooCol, d_P, d_buffer), "Failed to sort COO matrix by row");

    // Step 4: Apply the sorted permutation to the values array
    cusparseDnVecDescr_t vecX;
    cusparseSpVecDescr_t vecY;
    checkCusparseError(cusparseCreateDnVec(&vecX, nnz, d_cooVal, CUDA_R_64F), "Failed to create dense vector descriptor for source values");

    double* d_sortedValues;
    checkCudaError(cudaMalloc(&d_sortedValues, nnz * sizeof(double)), "Failed to allocate memory for sorted values");
    checkCusparseError(cusparseCreateSpVec(&vecY, nnz, nnz, d_P, d_sortedValues, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "Failed to create sparse vector descriptor for destination values");

    checkCusparseError(cusparseGather(cusparseHandle, vecX, vecY), "Failed to gather sorted values");

    // Copy sorted values back to the original array
    checkCudaError(cudaMemcpy(d_cooVal, d_sortedValues, nnz * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy sorted values back to original array");

    // Clean up
    cusparseDestroyDnVec(vecX);
    cusparseDestroySpVec(vecY);
    cudaFree(d_sortedValues);
    cudaFree(d_buffer);
    cudaFree(d_P);
}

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
        L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value, matrixA->nonzeros);
    cudaDeviceSynchronize();
    printf("Lower triangular matrix extracted\n");

    // Sort COO matrix before converting to CSR
    sortCOOMatrix(cusparseHandle, L_matrix->matrix->dim, L_matrix->matrix->dim, L_matrix->matrix->nonzeros,
        L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value);

    checkCusparseError(cusparseXcoo2csr(cusparseHandle, L_matrix->d_matC_row, matrixL_host->nonzeros, matrixL_host->dim, L_matrix->device_matC_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR

    //int* temp = (int*)malloc((L_matrix->matrix->dim + 1) * sizeof(int));
    //int* temp2 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    //int* temp3 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    //double* temp4 = (double*)malloc((L_matrix->matrix->nonzeros) * sizeof(double));
    //checkCudaError(cudaMemcpy(temp, L_matrix->device_matC_csrRowOffsets, (L_matrix->matrix->dim + 1) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 1");
    //checkCudaError(cudaMemcpy(temp2, L_matrix->d_matC_row, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 2");
    //checkCudaError(cudaMemcpy(temp3, L_matrix->d_matC_col, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 3");
    //checkCudaError(cudaMemcpy(temp4, L_matrix->d_matC_value, (L_matrix->matrix->nonzeros) * sizeof(double), cudaMemcpyDeviceToHost), "ERROR 3");

    //printf("FROM END: %d %d\n", matrixA->nonzeros, L_mat_nonzeros);
    ///*for (int i = L_mat_nonzeros; i > L_mat_nonzeros - 5; i--) {
    //    printf("%d %d %d        NONZEROS: %d    DIM: %d\n", temp[1], temp2[i - 1], temp3[i - 1], matrixL_host->nonzeros, matrixL_host->dim);
    //}*/
    //printf("\nFROM BEGINNING\n");
    //for (int i = 0; i < matrixA->dim+1; i++) {
    //    printf("CSR: %d     ROW: %d     COL: %d\n", temp[i], temp2[i], temp3[i]);
    //}
    //printf("\nFROM BEGINNING COO\n");
    //for (int i = 0; i < L_mat_nonzeros; i++) {
    //    printf("ROW: %d     COL: %d     VAL:%lf\n", temp2[i], temp3[i], temp4[i]);
    //}
    //printf("\nORIGINAL\n");
    //for (int i = 0; i < 8; i++) {
    //    printf("ROW: %d     COL: %d     VAL:%lf\n", bulkdata->matrix->row[i], bulkdata->matrix->col[i], bulkdata->matrix->value[i]);
    //}
    //printf("CSR TEST COMPLETE\n");
    //exit(EXIT_SUCCESS);
    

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