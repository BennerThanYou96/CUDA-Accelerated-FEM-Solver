#include "cuSOLVER_functions.h"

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
    double convergence_tolerance = 1e-9;

    printf("Beginning Cholesky solve\n");
    // Solve Ax = b using Cholesky
    checkCusolverError(cusolverSpDcsrlsvchol(cusolverHandle,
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
    printf("Cholesky solve completed\n\n");

    if (singularity != -1) {
        printf("WARNING: The matrix is singular at row %d", singularity);
    }

    // Copy result back to host
    cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, vectorSize * sizeof(double), cudaMemcpyDeviceToHost);
}
