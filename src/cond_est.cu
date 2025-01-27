#include <cond_est.h>

double condest(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata) {
	real condition_number, eigen_max, eigen_min, numerator, denominator;
	int iterations; // only required to catch returned value from PCG function
	int max_iter = 1000;
    double tolerance = 1e-9;
	int vectorSize = bulkdata->matrix->dim; // save size of vector for CUDA, cusparse and cublas functions. Comes up often.
    double* b_vector = (double*)malloc(vectorSize * sizeof(double));
    double* b_vector_device;
    double* b_p1;
    double eigenvalue = 0.0, prev_eigenvalue = 0.0, diff = 0.0;
    double norm;
    double computedNorm;
    double *convergence_vec;
    double neg_one = -1.0;

	cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
	cusparseDnVecDescr_t vec_MatA_x_descr;
	cusparseDnVecDescr_t vecX;
    cusparseDnVecDescr_t vecB;
    cusparseDnVecDescr_t vecBp1; // used for b plus 1
	cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecinput points to null_vec, vecoutput points to host_result_vector.
	real* matA_x_vector;

	real cs_alpha = 1.0, cs_beta = 0.0;
	size_t bufferSize = 0; // cuSparse buffer variables
	void* dBuffer = NULL;
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    checkCudaError(cudaMalloc(&b_vector_device, vectorSize * sizeof(double)), "Failed to allocate b_vector_device");
    checkCudaError(cudaMalloc(&b_p1, vectorSize * sizeof(double)), "Failed to allocate b_p1");
	checkCudaError(cudaMalloc(&matA_x_vector, vectorSize * sizeof(real)), "Failed to allocate matA_x_vector");
    checkCudaError(cudaMalloc(&convergence_vec, vectorSize * sizeof(real)), "Failed to allocate convergence_vec");
	checkCusparseError(cusparseCreateDnVec(&vecX, vectorSize, bulkdata->d_xvec, CUDA_PRECISION), "vecX descriptor fail"); // used for cusparse functions which require dense matrix
	checkCusparseError(cusparseCreateDnVec(&vec_MatA_x_descr, vectorSize, matA_x_vector, CUDA_PRECISION), "matA_x_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecB, vectorSize, b_vector_device, CUDA_PRECISION), "vecB descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecBp1, vectorSize, b_p1, CUDA_PRECISION), "vecBp1 descriptor fail");

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

	for (int i = 0; i < vectorSize; i++) {
		b_vector[i] = ((double)rand() / RAND_MAX); // Random values between 0 and 1
	}
	checkCudaError(cudaMemcpy(b_vector_device, b_vector, vectorSize * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy initial b_vector to device");
    checkCudaError(cudaMemcpy(bulkdata->d_bvector, b_vector, vectorSize * sizeof(double), cudaMemcpyHostToDevice), "Failed to copy initial b_vector to device");

    //---------------- MAX EIGEN BEGIN, power iteration method ------------------------
	printf("\n------Estimating largest eigenvalue------\n");
    // Normalize eigenvector
    dotProduct(cublasHandle, vectorSize, b_vector_device, 1, b_vector_device, 1, &norm);
    norm = sqrt(norm);
    real alpha = 1.0 / norm;
    checkCublasError(cublasDscal(cublasHandle, vectorSize, &alpha, b_vector_device, 1), "Failed to normalize eigenvector");

    // Iterative power iteration process
    for (int iter = 0; iter < max_iter; iter++) {
        // y = A * eigenvector
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecB, &cs_beta, vecBp1, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "Matrix-vector multiplication failed");

        e_norm(cublasHandle, vectorSize, b_p1, 1, &norm);
        norm = sqrt(norm);
        alpha = 1.0 / norm;
        checkCublasError(cublasDscal(cublasHandle, vectorSize, &alpha, b_p1, 1), "Failed to normalize eigenvector");

        scaledVectorAdd <<< gridSize, blockSize >>> (convergence_vec, b_p1, b_vector_device, neg_one, vectorSize); // convergence_vec = b_p1 - b_vector_device
        //scaledVectorAdd << < gridSize, blockSize >> > (h_vector, bulkdata->d_xvec, y_vector, alpha, vectorSize);
        e_norm(cublasHandle, vectorSize, convergence_vec, 1, &norm);

        // Check for convergence
        if (norm < tolerance) {
            printf("Converged after %d iterations. Largest eigenvalue: %f\n", iter + 1, eigenvalue);
            break;
        }

        // Update b vector
        checkCudaError(cudaMemcpy(b_vector_device, b_p1, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to update eigenvector");
    }
    // numerator = b^T * A * b, calculated in two steps
    // step 1, A * b = matA_x_vector
    checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecBp1, &cs_beta, vec_MatA_x_descr, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "mat-vec multiplication failed");
    // step 2, b^T * matA_x_vector
    dotProduct(cublasHandle, vectorSize, b_p1, 1, matA_x_vector, 1, &numerator);
    dotProduct(cublasHandle, vectorSize, b_p1, 1, b_p1, 1, &denominator); // denominator = b^T * b

    eigen_max = numerator / denominator;
    printf("Largest eigenvalue: %f\n", eigen_max);

    //---------------- MIN EIGEN BEGIN, shifted power method------------------------
	printf("\n------Estimating smallest eigenvalue------\n");
	iterations = PCG_Method(cusparseHandle, cublasHandle, bulkdata, JACOBI); // iterations not required, just catches returned value
	// numerator = x^T * A * x, calculated in two steps
	// step 1, A * x = matA_x_vector
	checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecX, &cs_beta, vec_MatA_x_descr, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "mat-vec multiplication failed");
	// step 2, x^T * matA_x_vector
	dotProduct(cublasHandle, vectorSize, bulkdata->d_xvec, 1, matA_x_vector, 1, &numerator);

	dotProduct(cublasHandle, vectorSize, bulkdata->d_xvec, 1, bulkdata->d_xvec, 1, &denominator); // denominator = x^T * x
	cudaDeviceSynchronize();
	
	eigen_min = numerator / denominator;
	printf("Smallest eigenvalue: %f\n", eigen_min);

	condition_number = eigen_max / eigen_min;
	printf("Condition number: %.3e\n", condition_number);

	cusparseDestroySpMat(matA);
	cusparseDestroyDnVec(vec_MatA_x_descr);
	cusparseDestroyDnVec(vecX);
	cusparseDestroyDnVec(vecinput);
	cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecB);
    cusparseDestroyDnVec(vecBp1);

	cudaFree(dBuffer);
    cudaFree(matA_x_vector);
    cudaFree(b_vector_device);
    cudaFree(b_p1);
    cudaFree(convergence_vec);
    free(b_vector);

	return condition_number;
}