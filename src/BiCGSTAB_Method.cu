#include <BiCGSTAB_Method.h>

int BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData *bulkdata) {
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecX points to null_vec, vecY points to host_result_vector.
    cusparseDnVecDescr_t vecP, vecV, vecT, vecS; // used to create descriptors pointing to arrays
    
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    double computedNorm, convergenceTolerance = 1e-9, b_norm, originalNorm; // Variables to hold the computed norm of the residual vector
    int divergenceThreshold = 100; // used to exit diverging solution
    double* residualVector, *r_hat_vector; // save a vector to the GPU to calculate residuals quickly with cublas, and r_hat which is constant vector copy of r0 = b
    double* v_vector, *p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    double alpha, beta, omega, rho, rho_plus_one; // scalar values
    double* s_vector, *t_vector; // defined in BiCGSTAB method
    int vectorSize = bulkdata->matrix->dim; // save size of vector for fucntions. Comes up often.
    double* h_vector; // used as intermediate variable in BiCGSTAB method
    int iteration_print = 1000;

    printf("\n------begin BiCGSTAB method------\n");
    // create matrix and buffer cusparse descriptors
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate deviceResidualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&v_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector"); // temporary variable for A*p
    checkCudaError(cudaMalloc(&r_hat_vector, vectorSize * sizeof(double)), "Failed to initialize r_hat_vector"); // constant vector, copy of r0
    checkCudaError(cudaMalloc(&s_vector, vectorSize * sizeof(double)), "Failed to initialize s_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&t_vector, vectorSize * sizeof(double)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&h_vector, vectorSize * sizeof(double)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(double)), "Failed to reset xvec"); // reset xvec from any previous solutions!

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b and p0 = r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector");
    checkCudaError(cudaMemcpy(p_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // p0 = r0 = b
    checkCudaError(cudaMemcpy(r_hat_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to r_hat"); // p0 = r0 = r_hat = b
    checkCudaError(cudaMemset(v_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // initialize to 0 for first call

    // create function-specific cusparse descriptors
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecV, vectorSize, v_vector, CUDA_R_64F), "matA_p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecT, vectorSize, t_vector, CUDA_R_64F), "vecT descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecS, vectorSize, s_vector, CUDA_R_64F), "vecS descriptor fail");

    // temp variables for while loop
    double alpha_denominator, omega_numerator, omega_denominator;
    int iteration = 0, itermax = 1000000;
    double neg_alpha, neg_omega;
    double one = 1.0;
    double* d_result;
    cudaMalloc(&d_result, sizeof(double));

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    printGPUMemoryUsage();

    euclideanNorm(gridSize, blockSize, residualVector, d_result, &b_norm, vectorSize); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
    cublasDdot(cublasHandle, vectorSize, residualVector, 1, residualVector, 1, &rho); // alpha_numerator = r^T * r

    #ifdef OUTPUT_DATA
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/86k_BiCGSTAB.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/250k_BiCGSTAB.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/500k_BiCGSTAB.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/1000k_BiCGSTAB.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/2000k_BiCGSTAB.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/3600k_BiCGSTAB.txt";
        char filename[] = "k_BiCGSTAB.txt";
        double* iteration_array = (double*)malloc(vectorSize * sizeof(double));
        double* time_array = (double*)malloc(vectorSize * sizeof(double));
        clock_t start = clock(), end;
    #endif

    while (1) {
        // step 1, v = matA_p_vector
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vecV, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*p mat-vec multiplication failed"); // v = A*p
        // step 2
        cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, v_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = rho / (alpha_denominator);

        neg_alpha = -alpha;
        // step 3
        scaledVectorAdd <<< gridSize, blockSize >>> (h_vector, bulkdata->d_xvec, p_vector, alpha, vectorSize); // h = x + alpha*p
        // step 4
        scaledVectorAdd <<< gridSize, blockSize >>> (s_vector, residualVector, v_vector, neg_alpha, vectorSize); // s = r - alpha*v = r - alpha*A*p
        // step 5
        euclideanNorm(gridSize, blockSize, s_vector, d_result, &computedNorm, vectorSize); // calculate norm of s-vector

        #ifdef OUTPUT_DATA
                iteration_array[iteration] = (computedNorm / b_norm); // append to convergence array for graphing later
                time_array[iteration] = (double)(clock() - start) / CLOCKS_PER_SEC;
        #endif

        // Check convergence and break if threshold met, part of step 5
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("S-Vector convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, h_vector, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector"); // copy result from device to host
            break; // break out of while loop
        }
        // step 6
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecS, &cs_beta, vecT, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*s mat-vec multiplication failed");
        //step 7
        cublasDdot(cublasHandle, vectorSize, t_vector, 1, s_vector, 1, &omega_numerator); // defines omega denominator
        cublasDdot(cublasHandle, vectorSize, t_vector, 1, t_vector, 1, &omega_denominator); // defines omega denominator
        cudaDeviceSynchronize();
        omega = omega_numerator / omega_denominator;
        neg_omega = -omega;
        // step 8
        scaledVectorAdd <<< gridSize, blockSize >>> (bulkdata->d_xvec, h_vector, s_vector, omega, vectorSize); // x = h + omega * s
        // step 9
        scaledVectorAdd <<< gridSize, blockSize >>> (residualVector, s_vector, t_vector, neg_omega, vectorSize); // r = s - omega * t
        // step 11
        cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, residualVector, 1, &rho_plus_one); // calculate rho_(k+1) before cudaDeviceSynchronization in euclideanNorm function
        // step 10
        euclideanNorm(gridSize, blockSize, residualVector, d_result, &computedNorm, vectorSize); // calculate norm of residual vector
        
        // Check convergence and break if threshold met, part of step 10
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("\nResidual convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector"); // copy result from device to host
            break; // break out of while loop
        }
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            exit(EXIT_FAILURE);
        }
        if (iteration == 0) { // set original norm for divergence criteria
            originalNorm = computedNorm;
        }
        //if (computedNorm >= originalNorm * divergenceThreshold) { // exit failure if divergence detected
        //    printf("\nDiverging solution detected after %d iterations! Norm of %lf exceeds threshold of %d times original norm (%lf)\n", iteration, computedNorm, divergenceThreshold, originalNorm);
        //    exit(EXIT_FAILURE);
        //}
        if (iteration % iteration_print == 0) {
            printf("Iteration: %d   Norm: %lf\n", iteration, (computedNorm / b_norm));
        }
        if (isnan(computedNorm)) {
            printf("Error: Norm is NaN!\n");
            //return 0;
            exit(EXIT_FAILURE);
        }
        // step 12
        beta = (rho_plus_one / rho) * (alpha / omega);
        rho = rho_plus_one; // update rho for next iteration
        // step 13
        compute_p <<< gridSize, blockSize >>> (p_vector, residualVector, v_vector, beta, omega, vectorSize); // p_(k+1) = r_k + beta*(p_k - omega * v_k)
        iteration++; // count iterations to prevent endless loop
    }
    
    // destroy handles and free memory
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecinput);
    cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecV);
    cusparseDestroyDnVec(vecT);
    cusparseDestroyDnVec(vecS);

    if (dBuffer) {
        cudaFree(dBuffer);       // Free temporary buffer
    }

    cudaFree(residualVector);
    cudaFree(r_hat_vector);
    cudaFree(p_vector);
    cudaFree(v_vector);
    cudaFree(s_vector);
    cudaFree(t_vector);
    cudaFree(h_vector);

    #ifdef OUTPUT_DATA
        saveConvergenceValuesToFile(filename, iteration_array, time_array, iteration + 1);
        free(iteration_array);
        free(time_array);
    #endif

	printf("\n------end BiCGSTAB method------\n");
    return iteration;
}
