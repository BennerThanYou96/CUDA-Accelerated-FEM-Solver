#include <CG_method.h>

int CG_method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata) {
    // create cuSparse variables, these are essentially copies of our matrix/vector data used for cuSparse functions
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecX points to null_vec, vecY points to host_result_vector.
    cusparseDnVecDescr_t vecP, vec_MatA_P_desc; // used to create descriptors pointing to arrays
    
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    real computedNorm, convergenceTolerance = 1e-9, b_norm, originalNorm; // Variables to hold the computed norm of the residual vector
    int divergenceThreshold = 10; // used to exit diverging solution // Variables to hold the computed norm of the residual vector
    real *residualVector; // save a vector to the GPU to calculate residuals quickly with cublas
    real *matA_p_vector, *p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    real cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    real alpha, beta; // scalar values
    int vectorSize = bulkdata->matrix->dim; // save size of vector for fucntions. Comes up often.
    int iteration_print = 1000;

    printf("\n------begin CG method------\n");
    // create matrix and buffer cusparse descriptors
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(real)), "Failed to allocate deviceResidualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(real)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(real)), "Failed to allocate matA_p_vector");
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(real)), "Failed to reset xvec"); // reset xvec from any previous solutions!

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b and p0 = r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector");
    checkCudaError(cudaMemcpy(p_vector, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // p0 = r0 = b
    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(real)), "Failed to initialize matA_p_vector"); // initialize to 0 for first call
    
    // create function-specific cusparse descriptors
    checkCusparseError(cusparseCreateDnVec(&vecP, bulkdata->matrix->dim, p_vector, CUDA_PRECISION), "p_vector descriptor fail");                    
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, bulkdata->matrix->dim, matA_p_vector, CUDA_PRECISION), "matA_p_vector descriptor fail");

    // temp variables for while loop
    real alpha_numerator, alpha_denominator, beta_numerator, beta_denominator;
    int iteration = 0, itermax = 100000;
    real neg_alpha; // used for residual calculation
    real one = 1.0; // used for p_k+1 calculation
    real* d_result;
    cudaMalloc(&d_result, sizeof(real));

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    printGPUMemoryUsage();

    //euclideanNorm(gridSize, blockSize, residualVector, d_result, &b_norm, vectorSize);
    e_norm(cublasHandle, vectorSize, residualVector, 1, &b_norm); // euclidean norm

    #ifdef OUTPUT_DATA
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/86k_CG.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/250k_CG.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/500k_CG.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/1000k_CG.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/2000k_CG.txt";
        //char filename[] = "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/3600k_CG.txt";
        char filename[] = "k_CG.txt";
        real* iteration_array = (real*)malloc(vectorSize * sizeof(real));
        real* time_array = (real*)malloc(vectorSize * sizeof(real));
        clock_t start = clock(), end;
    #endif;

    while (1) {
        dotProduct(cublasHandle, vectorSize, residualVector, 1, residualVector, 1, &alpha_numerator); // alpha_numerator = r^T * r
        // alpha_denominator  = p^T * A * p, done in two steps
        //step 1, A * p = matA_p_vector:
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "ERROR FOUND");
        //step 2, p^T * (denominator_temp)
        dotProduct(cublasHandle, vectorSize, p_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = alpha_numerator / alpha_denominator;
        neg_alpha = -alpha; // set alpha negative to account for r_k+1 = r_k - alpha*A*p_k
        
        /*printf("%f %f %f %f\n", alpha_numerator, alpha_denominator, alpha, computedNorm);
        if (iteration > 50) {
            exit(EXIT_SUCCESS);
        }*/

        //printMatData(bulkdata->d_mat_row, bulkdata->d_mat_col, bulkdata->d_mat_value, bulkdata->matrix->nonzeros, bulkdata->matrix->nonzeros);
        //exit(EXIT_SUCCESS);

        cublasAXPY(cublasHandle, vectorSize, &alpha, p_vector, 1, bulkdata->d_xvec, 1); // calculate x_k+1, null_vec becomes xvec for this operation
        
        cublasAXPY(cublasHandle, vectorSize, &neg_alpha, matA_p_vector, 1, residualVector, 1); // calculate r_k+1

        // Compute the L2 (Lebesgue, Euclidean) norm of the residual vector and input b-vector
        //euclideanNorm(gridSize, blockSize, residualVector, d_result, &computedNorm, vectorSize);
        e_norm(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // euclidean norm

        #ifdef OUTPUT_DATA
                iteration_array[iteration] = (computedNorm / b_norm); // append to convergence array for graphing later
                time_array[iteration] = (real)(clock() - start) / CLOCKS_PER_SEC;
        #endif        
        
        // Check convergence and break if threshold met
        if ((computedNorm/b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("\nConvergence achieved with norm: %f after %d iterations\n", (computedNorm / b_norm), iteration);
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
        //    printf("\nDiverging solution detected after %d iterations! Norm of %f exceeds threshold of %d times original norm (%f)\n", iteration, computedNorm, divergenceThreshold, originalNorm);
        //    exit(EXIT_FAILURE);
        //}
        if (iteration % iteration_print == 0) {
            printf("Iteration: %d   Norm: %f\n", iteration, (computedNorm / b_norm));
        }
        if (isnan(computedNorm)) {
            printf("Error: Norm is NaN!\n");
            exit(EXIT_FAILURE);
        }

        dotProduct(cublasHandle, vectorSize, residualVector, 1, residualVector, 1, &beta_numerator); // beta_numerator = r_k+1^T * r_k+1
        cudaDeviceSynchronize();
        beta = beta_numerator / alpha_numerator; // alpha_numerator = beta_denominator, we can skip a calculation and an assignment by using alpha_numerator directly

        //calculate p_k+1 = r_k+1 - beta*p_k
        inPlace_scaledVectorAdd <<< gridSize, blockSize >>> (p_vector, residualVector, beta, vectorSize);

        iteration++; // count iterations to prevent endless loop
    }
    // copy result from device to host
    checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(real), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");


    /*real* temp = (real*)malloc(vectorSize * sizeof(real));
    cudaMemcpy(temp, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToHost);
    for (int i = 0; i < vectorSize; i++) {
        printf("%f\n", temp[i]);
    }
    exit(EXIT_FAILURE);*/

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

    #ifdef OUTPUT_DATA
        saveConvergenceValuesToFile(filename, iteration_array, time_array, iteration + 1);
        free(iteration_array);
        free(time_array);
    #endif

    printf("\n------end CG method------\n");
    return iteration;
}