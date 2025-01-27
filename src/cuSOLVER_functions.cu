#include <cuSOLVER_functions.h>
#include <device_functions2.h>

void checkCusolverError(cusolverStatus_t err, const char* msg) {
    if (err != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "CUSOLVER Error: %s\n", msg);
        switch (err) {
        case CUSOLVER_STATUS_NOT_INITIALIZED:
            fprintf(stderr, "CUSOLVER_STATUS_NOT_INITIALIZED\n");
            break;
        case CUSOLVER_STATUS_ALLOC_FAILED:
            fprintf(stderr, "CUSOLVER_STATUS_ALLOC_FAILED\n");
            break;
        case CUSOLVER_STATUS_INVALID_VALUE:
            fprintf(stderr, "CUSOLVER_STATUS_INVALID_VALUE\n");
            break;
        case CUSOLVER_STATUS_ARCH_MISMATCH:
            fprintf(stderr, "CUSOLVER_STATUS_ARCH_MISMATCH\n");
            break;
        case CUSOLVER_STATUS_MAPPING_ERROR:
            fprintf(stderr, "CUSOLVER_STATUS_MAPPING_ERROR\n");
            break;
        case CUSOLVER_STATUS_EXECUTION_FAILED:
            fprintf(stderr, "CUSOLVER_STATUS_EXECUTION_FAILED\n");
            break;
        case CUSOLVER_STATUS_INTERNAL_ERROR:
            fprintf(stderr, "CUSOLVER_STATUS_INTERNAL_ERROR\n");
            break;
        case CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
            fprintf(stderr, "CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED\n");
            break;
        default:
            fprintf(stderr, "Unknown CUSOLVER error\n");
            break;
        }
    }
}

cusparseMatDescr_t createMatrixDescriptor() {
    cusparseMatDescr_t descrA;

    // Create the matrix descriptor
    cusparseCreateMatDescr(&descrA); 

    // Set the matrix type to symmetric, as Cholesky factorization assumes a symmetric matrix
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL); // using CUSPARSE_MATRIX_TYPE_SYMMETRIC doesn't work, cholesky solve only supports general type
    
    // Set the fill mode to lower because Cholesky works on the lower triangular part
    cusparseSetMatFillMode(descrA, CUSPARSE_FILL_MODE_LOWER);

    // Set the matrix index base to zero (if your CSR format uses zero-based indexing)
    cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO);

    return descrA;
}

void cuSOLVER_cholesky(cusolverSpHandle_t cusolverHandle, FEAData* bulkdata) {
	MatrixEntry *matrix = bulkdata->matrix; // local pointer for readability
	VectorEntry *b_vector = bulkdata->vector; // local pointer for readability
    cusparseMatDescr_t matA = createMatrixDescriptor();

	int singularity; // stores -1 if matrix is  symmetric positive definite
    int vectorSize = bulkdata->matrix->dim;
    real convergence_tolerance = 1e-9;

    printf("Beginning Cholesky solve\n");
    // Solve Ax = b using Cholesky

#ifdef SINGLE_PRECISION
    checkCusolverError(cusolverSpScsrlsvchol(cusolverHandle,
        vectorSize,
        bulkdata->matrix->nonzeros,
        matA, // matrix descriptor
        bulkdata->d_mat_value,
        bulkdata->device_csrRowOffsets,
        bulkdata->d_mat_col,
        bulkdata->d_bvector,
        convergence_tolerance,
        3, // 0 Doesn't work! 1 and 2 both take approximately three times longer
        bulkdata->d_xvec,
        &singularity), "Cholesky solve failed");
    
#else
    checkCusolverError(cusolverSpDcsrlsvchol(cusolverHandle,
        vectorSize,
        bulkdata->matrix->nonzeros,
        matA, // matrix descriptor
        bulkdata->d_mat_value,
        bulkdata->device_csrRowOffsets,
        bulkdata->d_mat_col,
        bulkdata->d_bvector,
        convergence_tolerance,
        3, // 0 Doesn't work without RCM! 1 and 2 both take approximately three times longer than 3.
        bulkdata->d_xvec,
        &singularity), "Cholesky solve failed");
#endif
    printf("Cholesky solve completed\n\n");
    if (singularity != -1) {
        printf("WARNING: The matrix is singular at row %d", singularity);
    }

    // Copy result back to host
    cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, vectorSize * sizeof(real), cudaMemcpyDeviceToHost);
}

void save_RCM_file(char* filename, FEAData* bulkdata) {
    MatrixEntry* matrix = bulkdata->matrix;

    // Open file for writing
    FILE* file = fopen(filename, "w");
    if (file == NULL) {
        printf("Error: Could not open file %s for writing.\n", filename);
        return;
    }

    // Write matrix entries in "row col value" format
    for (int i = 0; i < matrix->nonzeros; i++) {
        //printf("%d %d %.15g\n", cooRows[i], newColumns[i], newValues[i]);
        fprintf(file, "%d %d %.15g\n", matrix->row[i], matrix->col[i], matrix->value[i]);
    }

    // Close the file
    fclose(file);
    printf("RCM matrix saved to %s\n", filename);


    char vectorFilename[] = "C:/Users/benne/OneDrive/BA 2/Code/RCM_vector.txt";
    VectorEntry* vector = bulkdata->vector;

    // Open file for writing
    FILE* vectorFile = fopen(vectorFilename, "w");
    if (vectorFile == NULL) {
        printf("Error: Could not open file %s for writing.\n", vectorFilename);
        return;
    }

    // Write matrix entries in "row col value" format
    for (int i = 0; i < matrix->dim; i++) {
        //printf("%d %d %.15g\n", cooRows[i], newColumns[i], newValues[i]);
        fprintf(vectorFile, "%.15g\n", vector->value[i]);
    }

    // Close the file
    fclose(vectorFile);
    printf("RCM matrix saved to %s\n", vectorFilename);
}

void RCM_sort(cusparseHandle_t cusparseHandle, cusolverSpHandle_t cusolverHandle, FEAData* bulkdata, int RCMsave) {
    int nonzeros = bulkdata->matrix->nonzeros;
    int dim = bulkdata->matrix->dim;

    // Step 1: Allocate host memory for the CSR matrix and permutation vector
    int* h_csrRowPtr = (int*)malloc((dim + 1) * sizeof(int));
    int* h_csrColInd = (int*)malloc(nonzeros * sizeof(int));
    int* h_permutation = (int*)malloc(dim * sizeof(int));
    real* h_values = (real*)malloc(nonzeros * sizeof(real));

    // Step 2: Copy CSR data from device to host
    cudaMemcpy(h_csrRowPtr, bulkdata->device_csrRowOffsets, (dim + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_csrColInd, bulkdata->d_mat_col, nonzeros * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_values, bulkdata->d_mat_value, nonzeros * sizeof(real), cudaMemcpyDeviceToHost);

    // Create matrix descriptor for cusolverSpXcsrsymrcmHost
    cusparseMatDescr_t descrA;
    cusparseCreateMatDescr(&descrA);
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO);

    // Step 3: Generate the RCM permutation vector using cusolverSpXcsrsymrcmHost
    checkCusolverError(cusolverSpXcsrsymrcmHost(cusolverHandle, dim, nonzeros, descrA, h_csrRowPtr, h_csrColInd, h_permutation), "RCM algorithm failed");
    
    int* cooRows = (int*)malloc(nonzeros * sizeof(int));

    for (int row = 0; row < dim; row++) {
        int rowStart = h_csrRowPtr[row];
        int rowEnd = h_csrRowPtr[row + 1];
        // For each non-zero entry in the row, set the corresponding COO row index
        for (int j = rowStart; j < rowEnd; j++) {
            cooRows[j] = row;
        }
    }

    int* newRows = (int*)malloc((nonzeros) * sizeof(int));
    int* newColumns = (int*)malloc(nonzeros * sizeof(int));
    real* newValues = (real*)malloc(nonzeros * sizeof(real));
    real* newVector = (real*)malloc(dim * sizeof(real));
    int* new_perm = (int*)malloc(dim * sizeof(int));

    //int* temp_perm = (int*)malloc(dim * sizeof(int));


    for (int i = 0; i < dim; i++) {
        new_perm[h_permutation[i]] = i;
        newVector[i] = bulkdata->vector->value[h_permutation[i]];
    }

    for (int i = 0; i < nonzeros; i++) { // create array containing reordered rows, where each entry represents the number of nonzeros in that row
        newRows[i] = new_perm[cooRows[i]];
        newColumns[i] = new_perm[h_csrColInd[i]];
        newValues[i] = h_values[i];
    }

    // copy new values back to host and device
    memcpy(bulkdata->matrix->row, newRows, nonzeros * sizeof(int));
    memcpy(bulkdata->matrix->col, newColumns, nonzeros * sizeof(int));
    memcpy(bulkdata->matrix->value, newValues, nonzeros * sizeof(real));
    memcpy(bulkdata->vector->value, newVector, dim * sizeof(real));
    checkCudaError(cudaMemcpy(bulkdata->d_mat_row, newRows, nonzeros * sizeof(int), cudaMemcpyHostToDevice), "newRows copy failed");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_col, newColumns, nonzeros * sizeof(int), cudaMemcpyHostToDevice), "newColumns copy failed");
    checkCudaError(cudaMemcpy(bulkdata->d_mat_value, newValues, nonzeros * sizeof(real), cudaMemcpyHostToDevice), "newValues copy failed");
    checkCudaError(cudaMemcpy(bulkdata->d_bvector, newVector, dim * sizeof(real), cudaMemcpyHostToDevice), "newVector copy failed");

    if (RCMsave) {
        char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/RCM_sparsity.txt";
        save_RCM_file(filename, bulkdata);
    }

    // Step 9: Clean up allocated resources
    cusparseDestroyMatDescr(descrA);
    free(h_csrRowPtr);
    free(h_csrColInd);
    free(h_permutation);
    free(h_values);
    free(newRows);
    free(newColumns);
    free(newValues);
    free(newVector);
    free(cooRows);
    free(new_perm);
}
