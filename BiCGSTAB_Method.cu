#include "BiCGSTAB_Method.h"

void BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData *bulkdata) {
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecX points to null_vec, vecY points to host_result_vector.
    cusparseDnVecDescr_t vecP, vec_MatA_P_desc, vecT, vecS; // used to create descriptors pointing to arrays
    
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    double computedNorm, convergenceTolerance = 1e-9, b_norm; // Variables to hold the computed norm of the residual vector
    double* residualVector, *r_hat_vector; // save a vector to the GPU to calculate residuals quickly with cublas, and r_hat which is constant vector copy of r0 = b
    double* matA_p_vector, *p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    double alpha, beta, omega, rho, rho_plus_one; // scalar values
    double* s_vector, *t_vector; // defined in BiCGSTAB method
    int vectorSize = bulkdata->matrix->dim; // save size of vector for fucntions. Comes up often.
    double* h_vector; // used as intermediate variable in BiCGSTAB method

    // create matrix and buffer cusparse descriptors
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate deviceResidualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector"); // temporary variable for A*p
    checkCudaError(cudaMalloc(&r_hat_vector, vectorSize * sizeof(double)), "Failed to initialize r_hat_vector"); // constant vector, copy of r0
    checkCudaError(cudaMalloc(&s_vector, vectorSize * sizeof(double)), "Failed to initialize s_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&t_vector, vectorSize * sizeof(double)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&h_vector, vectorSize * sizeof(double)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(double)), "Failed to initialize xvec"); // reset xvec from any previous solutions!

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b and p0 = r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector");
    checkCudaError(cudaMemcpy(p_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // p0 = r0 = b
    checkCudaError(cudaMemcpy(r_hat_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to r_hat"); // p0 = r0 = r_hat = b
    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // initialize to 0 for first call

    // create function-specific cusparse descriptors
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, vectorSize, matA_p_vector, CUDA_R_64F), "matA_p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecT, vectorSize, t_vector, CUDA_R_64F), "vecT descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecS, vectorSize, s_vector, CUDA_R_64F), "vecS descriptor fail");

    // temp variables for while loop
    double alpha_denominator, omega_numerator, omega_denominator;
    int iteration = 0, itermax = 100000;
    double neg_alpha, neg_omega;
    double one = 1.0;
    
    // CUDA configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    printf("\n------begin BiCGSTAB method------\n");

    cublasDnrm2(cublasHandle, bulkdata->matrix->dim, bulkdata->d_bvector, 1, &b_norm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
    cublasDdot(cublasHandle, vectorSize, residualVector, 1, residualVector, 1, &rho); // alpha_numerator = r^T * r

    while (1) {
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*p mat-vec multiplication failed"); // v = A*p
        
        cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = rho / alpha_denominator;
        neg_alpha = -alpha;

        scaledVectorAdd <<< gridSize, blockSize >> > (h_vector, bulkdata->d_xvec, p_vector, alpha, vectorSize); // h = x + alpha*p
        scaledVectorAdd <<< gridSize, blockSize >>> (s_vector, residualVector, matA_p_vector, neg_alpha, vectorSize); // s = r - alpha*v = r - alpha*A*p

        cublasDnrm2(cublasHandle, vectorSize, s_vector, 1, &computedNorm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
        printf("%lf", computedNorm);
        if (iteration > 35) {
            exit(EXIT_FAILURE);
        }
        // Check convergence and break if threshold met
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("S-Vector convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, h_vector, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector"); // copy result from device to host
            break; // break out of while loop
        }

        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecS, &cs_beta, vecT, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*s mat-vec multiplication failed");

        cublasDdot(cublasHandle, vectorSize, t_vector, 1, s_vector, 1, &omega_numerator); // defines omega denominator
        cublasDdot(cublasHandle, vectorSize, t_vector, 1, t_vector, 1, &omega_denominator); // defines omega denominator
        cudaDeviceSynchronize();

        omega = omega_numerator / omega_denominator;
        neg_omega = -omega;

        scaledVectorAdd <<< gridSize, blockSize >>> (bulkdata->d_xvec, h_vector, s_vector, omega, vectorSize); // x = h + omega * s
        scaledVectorAdd <<< gridSize, blockSize >>> (residualVector, s_vector, t_vector, neg_omega, vectorSize); // r = s - omega * t

        cublasDnrm2(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
        cublasDdot(cublasHandle, vectorSize, residualVector, 1, residualVector, 1, &rho_plus_one); // calculate rho_(k+1) before cudaDeviceSynchronize call
        
        // Check convergence and break if threshold met
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("\nResidual convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector"); // copy result from device to host
            break; // break out of while loop
        }
        
        beta = (alpha / omega) * (rho_plus_one / rho);
        rho = rho_plus_one; // update rho for next iteration

        compute_p <<< gridSize, blockSize >>> (p_vector, residualVector, matA_p_vector, beta, omega, vectorSize);

        iteration++; // count iterations to prevent endless loop
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            exit(EXIT_FAILURE);
        }
        printf("Iteration: %d   Norm: %lf\n", iteration, computedNorm);
    }

    //double* temp = (double*)malloc(3 * sizeof(double));
    //cudaMemcpy(temp, bulkdata->d_xvec, (3) * sizeof(double), cudaMemcpyDeviceToHost);
    //for (int i = 0; i < 3; i++) {
    //    printf("%lf\n", bulkdata->host_result_vector[i]);
    //}
    //exit(EXIT_FAILURE);
    
    // destroy handles and free memory
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecinput);
    cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vec_MatA_P_desc);

    if (dBuffer) {
        cudaFree(dBuffer);       // Free temporary buffer
    }
    cudaFree(residualVector);
    cudaFree(p_vector);
    cudaFree(matA_p_vector);
	printf("\n------end BiCGSTAB method------\n");
}
