#include "cuSOLVER_functions.h"

cusparseMatDescr_t createMatrixDescriptor() {
    cusparseMatDescr_t descrA;

    // Create the matrix descriptor
    cusparseCreateMatDescr(&descrA);

    // Set the matrix type to symmetric, as Cholesky factorization assumes a symmetric matrix
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_SYMMETRIC);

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

    printf("BEGINNING");
    // Solve Ax = b using Cholesky
    cusolverSpDcsrlsvchol(cusolverHandle,
        vectorSize,
        bulkdata->matrix->nonzeros,
        matA, // matrix descriptor
        bulkdata->d_mat_value,
        bulkdata->device_csrRowOffsets,
        bulkdata->d_mat_col,
        bulkdata->d_bvector,
        convergence_tolerance,
        0,
        bulkdata->d_xvec,
        &singularity);
    printf("Finished");

    if (singularity != -1) {
        printf("WARNING: The matrix is singular at row %d", singularity);
    }

    // Copy result back to host
    cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, vectorSize * sizeof(double), cudaMemcpyDeviceToHost);
}
