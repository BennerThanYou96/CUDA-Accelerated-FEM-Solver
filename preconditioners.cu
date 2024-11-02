#include "preconditioners.h"

void sortCOOMatrix(cusparseHandle_t cusparseHandle, int rows, int cols, int nnz, int* d_cooRow, int* d_cooCol, double* d_cooVal) {
    // Step 1: Create arrays for sorted values and permutation, permutation is used for sorting value array after row-column sort
    int* d_permutation;
    double* d_values_sorted;
    void* d_buffer;
    size_t bufferSize;

    // Allocate memory for sorted values and permutation array
    checkCudaError(cudaMalloc((void**)&d_values_sorted, nnz * sizeof(double)), "Failed to allocate memory for sorted values");
    checkCudaError(cudaMalloc((void**)&d_permutation, nnz * sizeof(int)), "Failed to allocate memory for permutation array");

    // Step 2: Create descriptors for sparse and dense vectors
    cusparseSpVecDescr_t vec_permutation;
    cusparseDnVecDescr_t vec_values;

    // Create a sparse vector descriptor for permutation and a dense vector for the original values
    checkCusparseError(cusparseCreateSpVec(&vec_permutation, nnz, nnz, d_permutation, d_values_sorted, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "Failed to create sparse vector descriptor for permutation");
    checkCusparseError(cusparseCreateDnVec(&vec_values, nnz, d_cooVal, CUDA_R_64F), "Failed to create dense vector descriptor for values");

    // Step 3: Determine buffer size required for sorting
    checkCusparseError(cusparseXcoosort_bufferSizeExt(cusparseHandle, rows, cols, nnz, d_cooRow, d_cooCol, &bufferSize), "Failed to determine buffer size for COO sorting");

    // Allocate the buffer memory needed for sorting
    checkCudaError(cudaMalloc(&d_buffer, bufferSize), "Failed to allocate buffer for sorting");

    // Step 4: Create an identity permutation array to retain initial order
    checkCusparseError(cusparseCreateIdentityPermutation(cusparseHandle, nnz, d_permutation), "Failed to create identity permutation");

    // Step 5: Sort the COO matrix by rows (and by columns within rows)
    checkCusparseError(cusparseXcoosortByRow(cusparseHandle, rows, cols, nnz, d_cooRow, d_cooCol, d_permutation, d_buffer), "Failed to sort COO matrix by rows");

    // Step 6: Apply the sorted permutation to the values array to reorder them according to sorted row and column indices
    checkCusparseError(cusparseGather(cusparseHandle, vec_values, vec_permutation), "Failed to gather sorted values");

    // Step 7: Copy sorted values back to the original values array
    checkCudaError(cudaMemcpy(d_cooVal, d_values_sorted, nnz * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy sorted values back to the original array");

    // Step 8: Clean up allocated resources
    checkCusparseError(cusparseDestroyDnVec(vec_values), "Failed to destroy dense vector descriptor");
    checkCusparseError(cusparseDestroySpVec(vec_permutation), "Failed to destroy sparse vector descriptor");
    checkCudaError(cudaFree(d_values_sorted), "Failed to free sorted values memory");
    checkCudaError(cudaFree(d_buffer), "Failed to free buffer memory");
    checkCudaError(cudaFree(d_permutation), "Failed to free permutation array memory");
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

    //Sort the COO matrix by row and column before converting to CSR
    sortCOOMatrix(cusparseHandle, L_matrix->matrix->dim, L_matrix->matrix->dim, L_matrix->matrix->nonzeros, L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value);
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

    //extractSSORlowerTriangle <<< gridSize, blockSize >>> (bulkdata->d_mat_row, bulkdata->d_mat_col, bulkdata->d_mat_value,
    //    L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value, matrixA->nonzeros);
    //cudaDeviceSynchronize();


    int* temprow = (int*)malloc((L_mat_nonzeros) * sizeof(int));
    int* tempcol = (int*)malloc((L_mat_nonzeros) * sizeof(int));
    double* tempval = (double*)malloc((L_mat_nonzeros) * sizeof(double));
    int position = 0;

    for (int i = 0; i < matrixA->nonzeros; i++) {
        if (matrixA->row[i] > matrixA->col[i]) {
            temprow[position] = matrixA->row[i];
            tempcol[position] = matrixA->col[i];
            tempval[position] = matrixA->value[i];
            position++;
        }
        else if (matrixA->row[i] == matrixA->col[i]) {
            temprow[position] = matrixA->row[i];
            tempcol[position] = matrixA->col[i];
            tempval[position] = sqrt(matrixA->value[i]); // math.h included in device_functions.h
            position++;
        }
    }

    printf("%lf %d %d %d %d\n", tempval[L_mat_nonzeros - 2], temprow[L_mat_nonzeros - 2], tempcol[L_mat_nonzeros - 2], position, L_mat_nonzeros);
    printf("%lf %d %d\n", matrixA->value[matrixA->nonzeros - 1], matrixA->row[matrixA->nonzeros - 1], matrixA->col[matrixA->nonzeros - 1]);
    printf("%d\n", (matrixA->nonzeros - matrixA->dim) / 2 + matrixA->dim);
    exit(EXIT_SUCCESS);

    checkCudaError(cudaMemcpy(L_matrix->d_matC_row, temprow, (L_mat_nonzeros) * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy temprow");
    checkCudaError(cudaMemcpy(L_matrix->d_matC_col, tempcol, (L_mat_nonzeros) * sizeof(int), cudaMemcpyHostToDevice), "Failed to copy tempcol");
    checkCudaError(cudaMemcpy(L_matrix->d_matC_value, tempval, (L_mat_nonzeros) * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy tempval");
    printf("Lower triangular matrix extracted\n");

    int* temp = (int*)malloc((L_matrix->matrix->dim + 1) * sizeof(int));
    int* temp2 = (int*)malloc((L_mat_nonzeros) * sizeof(int));
    int* temp3 = (int*)malloc((L_mat_nonzeros) * sizeof(int));
    double* temp4 = (double*)malloc((L_mat_nonzeros) * sizeof(double));
    checkCudaError(cudaMemcpy(temp, L_matrix->device_matC_csrRowOffsets, (L_matrix->matrix->dim + 1) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 1");
    checkCudaError(cudaMemcpy(temp2, L_matrix->d_matC_row, (L_mat_nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 2");
    checkCudaError(cudaMemcpy(temp3, L_matrix->d_matC_col, (L_mat_nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 3");
    checkCudaError(cudaMemcpy(temp4, L_matrix->d_matC_value, (L_mat_nonzeros) * sizeof(double), cudaMemcpyDeviceToHost), "ERROR 3");

    printf("MAT A NNZ: %d  LMAT NNZ: %d\n\n", matrixA->nonzeros, L_mat_nonzeros);
    /*for (int i = L_mat_nonzeros; i > L_mat_nonzeros - 5; i--) {
        printf("%d %d %d        NONZEROS: %d    DIM: %d\n", temp[1], temp2[i - 1], temp3[i - 1], matrixL_host->nonzeros, matrixL_host->dim);
    }*/
    printf("\nSTATION 1\n");
    for (int i = 0; i < L_matrix->matrix->nonzeros; i++) {
        //printf("CSR: %d     ROW: %d     COL: %d     VAL: %.20lf\n", temp[i], temp2[i], temp3[i], temp4[i]);
        if (temp4[i] == 0) {
            printf("FAILURE FOUND %d\n", i);
            //exit(EXIT_SUCCESS);
        }
        if (temp2[i] == 0 && temp3[i] == 0) {
            printf("FIRST ROW FOUND %d\n", i);
            printf("ROW: %d     COL: %d     VAL: %.20lf\n", temp2[L_mat_nonzeros-1], temp3[L_mat_nonzeros - 1], temp4[L_mat_nonzeros - 1]);
            //exit(EXIT_SUCCESS);
        }
    }
    printf("\nSUCCESS");
    exit(EXIT_SUCCESS);


    //Sort the COO matrix by row and column before converting to CSR
    sortCOOMatrix(cusparseHandle, L_matrix->matrix->dim, L_matrix->matrix->dim, L_matrix->matrix->nonzeros, L_matrix->d_matC_row, L_matrix->d_matC_col, L_matrix->d_matC_value);
    checkCusparseError(cusparseXcoo2csr(cusparseHandle, L_matrix->d_matC_row, matrixL_host->nonzeros, matrixL_host->dim, L_matrix->device_matC_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR


    //int* temp = (int*)malloc((L_matrix->matrix->dim + 1) * sizeof(int));
    //int* temp2 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    //int* temp3 = (int*)malloc((L_matrix->matrix->nonzeros) * sizeof(int));
    //double* temp4 = (double*)malloc((L_matrix->matrix->nonzeros) * sizeof(double));
    checkCudaError(cudaMemcpy(temp, L_matrix->device_matC_csrRowOffsets, (L_matrix->matrix->dim + 1) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 1");
    checkCudaError(cudaMemcpy(temp2, L_matrix->d_matC_row, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 2");
    checkCudaError(cudaMemcpy(temp3, L_matrix->d_matC_col, (L_matrix->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 3");
    checkCudaError(cudaMemcpy(temp4, L_matrix->d_matC_value, (L_matrix->matrix->nonzeros) * sizeof(double), cudaMemcpyDeviceToHost), "ERROR 3");

    printf("FROM END: %d %d\n", matrixA->nonzeros, L_mat_nonzeros);
    /*for (int i = L_mat_nonzeros; i > L_mat_nonzeros - 5; i--) {
        printf("%d %d %d        NONZEROS: %d    DIM: %d\n", temp[1], temp2[i - 1], temp3[i - 1], matrixL_host->nonzeros, matrixL_host->dim);
    }*/
    printf("\nSTATION 2\n");
    for (int i = 0; i < 10; i++) {
        //printf("CSR: %d     ROW: %d     COL: %d     VAL: %.20lf\n", temp[i], temp2[i], temp3[i], temp4[i]);
        if (temp4[i] == 0) {
            printf("FAILURE FOUND %d\n", i);
            printf("CSR: %d     ROW: %d     COL: %d     VAL: %.20lf\n", temp[i], temp2[i], temp3[i], temp4[i]);
        }
        if (temp2[i] == 0 && temp3[i] == 0) {
            printf("FIRST ROW FOUND %d\n", i);
            printf("CSR: %d     ROW: %d     COL: %d     VAL: %.20lf\n", temp[i], temp2[i], temp3[i], temp4[i]);
            //exit(EXIT_SUCCESS);
        }
    }
    printf("MADE END");
    //exit(EXIT_SUCCESS);
    //CONTINUE HERE WHY ARE READS NOT WORKING
    free(temp);
    free(temp2);
    free(temp4);
    temp = (int*)malloc((bulkdata->matrix->nonzeros) * sizeof(int));
    temp2 = (int*)malloc((bulkdata->matrix->nonzeros) * sizeof(int));
    temp4 = (double*)malloc((bulkdata->matrix->nonzeros) * sizeof(double));

    checkCudaError(cudaMemcpy(temp, bulkdata->d_mat_row, (bulkdata->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 1");
    checkCudaError(cudaMemcpy(temp2, bulkdata->d_mat_col, (bulkdata->matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost), "ERROR 2");
    checkCudaError(cudaMemcpy(temp4, bulkdata->d_mat_value, (bulkdata->matrix->nonzeros) * sizeof(double), cudaMemcpyDeviceToHost), "ERROR 3");

    printf("\nORIGINAL\n");
    for (int i = 0; i < 10; i++) {
        printf("ROW: %d     COL: %d     VAL:%lf\n", temp[i], temp2[i], temp4[i]);
    }
    printf("\n%lf %d %d\n", temp4[6573447], temp[6573447], temp2[6573447]);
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