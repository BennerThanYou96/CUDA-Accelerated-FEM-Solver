#include <PCG_Method.h>

int PCG_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
    // create cuSparse variables, these are essentially copies of our matrix/vector data used for cuSparse functions
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecinput points to null_vec, vecoutput points to host_result_vector.
    cusparseDnVecDescr_t vecP, vec_MatA_P_desc; // used to create descriptors pointing to arrays
    cusparseDnVecDescr_t vecZ; // vecZ needed for PCG
    cusparseDnVecDescr_t vecRes; // Dense matrix format needed for forward backwards solve function (cusparseSpSM_solve)
    cusparseDnVecDescr_t vecTempA; // cusparse descriptor for temporary variable

    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    real computedNorm, convergenceTolerance = 1e-9, b_norm, originalNorm; // Variable to hold the computed norm of the residual vector
    int divergenceThreshold = 10; // used to exit diverging solution
    real* residualVector; // save a vector to the GPU to calculate residuals quickly with cublas
    real* matA_p_vector, * p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    real cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    real alpha, beta; // scalar values
    int vectorSize = bulkdata->matrix->dim; // save size of vector for CUDA, cusparse and cublas functions. Comes up often.
    real* z_vector; // M * z = r
    real* a_vector; // vector for temporary variable used for forward-backwards solve
    int iteration_print; // accounts for convergence speed by preconditioner

    // define L matrix in gpu memory and create cusparse descriptor, create temporary a variable for triangular solve as well
    PreconMatrixData* L_matrix = (PreconMatrixData*)malloc(sizeof(PreconMatrixData)); // lower triangular matrix
    L_matrix->matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // allocate host-side matrix memory
    cusparseSpMatDescr_t matL; // cusparse descriptor for lower triangular matrix

    printf("\n------begin PCG method------\n");
    // create A-matrix and buffer cusparse descriptors, vecinput and vecoutput just used for buffer size definition
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    size_t freeMemStart, freeMemEnd, totalMem;
    cudaMemGetInfo(&freeMemStart, &totalMem);

    switch (preconType) { // select preconditioner
        case JACOBI:
            printf("\nInitializing Jacobi Preconditioner\n");
            jacobi_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
            iteration_print = 1000;
            break;
        case SSOR:
            printf("\nInitializing SSOR Preconditioner\n");
            SSOR_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL); // preconMatrixC is actually the matrix (D+L)*sqrt(D^-1) for the SSOR preconditioner
            iteration_print = 50;
            break;
        default:
            printf("\nUnknown Preconditioner\n");
            exit(EXIT_FAILURE);
    }
    cudaDeviceSynchronize();
    cudaMemGetInfo(&freeMemEnd, &totalMem);
    printf("%.2f MB of GPU memory used for preconditioner\n", (freeMemStart - freeMemEnd) / (1024.0 * 1024.0));

    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(real)), "Failed to allocate residualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(real)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(real)), "Failed to allocate matA_p_vector");
    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(real)), "Failed to allocate z_vector"); // intiialize z_vector
    checkCudaError(cudaMalloc(&a_vector, vectorSize * sizeof(real)), "Failed to allocate a_vector"); // intiialize a_vector
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(real)), "Failed to reset xvec"); // reset xvec from any previous solutions
    checkCusparseError(cusparseCreateDnVec(&vecTempA, vectorSize, a_vector, CUDA_PRECISION), "p_vector descriptor fail"); // used for cusparse functions which require dense matrix
    checkCusparseError(cusparseCreateDnVec(&vecZ, vectorSize, z_vector, CUDA_PRECISION), "vecZ descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecRes, vectorSize, residualVector, CUDA_PRECISION), "vecRes descriptor fail");

    // residualVector = r = b - A*x, assuming x0 = 0, therefore r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector"); // THIS IS THE PROBLEM LINE!!!!!!!!!!

    // Allocate memory for forwards-backwards solve
    size_t bufferSize_forward = 0, bufferSize_backward = 0;
    void *b_forward = nullptr, *b_backward = nullptr;
    cusparseSpSVDescr_t spSVforward = NULL, spSVbackward = NULL;

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    switch (preconType) {
    case JACOBI:
        Jacobi_Solve <<< gridSize, blockSize >>> (z_vector, L_matrix->d_matC_value, residualVector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
        break;
    case SSOR:
        cusparseSpSV_createDescr(&spSVforward);
        cusparseSpSV_createDescr(&spSVbackward);
        create_triangular_solve_descriptors(cusparseHandle, spSVforward, bufferSize_forward, &b_forward, spSVbackward, bufferSize_backward, &b_backward, matL, vecRes, vecTempA, vecZ);
        triangular_solve(cusparseHandle, matL, vecZ, vecRes, vecTempA, spSVforward, spSVbackward); // solve M*z_(k+1) = r_(k+1) for z with forward backwards solve
        break;
    }

    checkCudaError(cudaMemcpy(p_vector, z_vector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector");
    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(real)), "Failed to initialize matA_p_vector"); // intermediate variable, initialize to 0 for first call
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_PRECISION), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, vectorSize, matA_p_vector, CUDA_PRECISION), "matA_p_vector descriptor fail");

    // temp variables for while loop
    real alpha_numerator, alpha_denominator, beta_numerator, beta_denominator;
    int iteration = 0, itermax = 100000;
    real neg_alpha;
    real one = 1.0;
    real* d_result;
    cudaMalloc(&d_result, sizeof(real));

    printGPUMemoryUsage();
    //euclideanNorm(gridSize, blockSize, residualVector, d_result, &b_norm, vectorSize);
    e_norm(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // euclidean norm

    #ifdef PROFILING
        cudaProfilerStart();
        nvtxRangePush("Region of Interest"); // Start profiling
    #endif
    #ifdef OUTPUT_DATA
        //char fileSize[] = "86k";
        //char fileSize[] = "250k";
        //char fileSize[] = "500k";
        //char fileSize[] = "1000k";
        char fileSize[] = "k";
        //char fileSize[] = "3600k";
        char filename[256];
        char *method;
        switch (preconType) {
        case JACOBI:
            method = "Jacobi";
            break;
        case SSOR:
            method = "SSOR";
            break;
        }
        //snprintf(filename, 256, "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/%s_%sPCG.txt", fileSize, method);
        snprintf(filename, 256, "%s_%sPCG.txt", fileSize, method);
        real* iteration_array = (real*)malloc(vectorSize * sizeof(real));
        real* time_array = (real*)malloc(vectorSize * sizeof(real));
        clock_t start = clock(), end;
    #endif

    while (1) {
        dotProduct(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &alpha_numerator); // alpha_numerator = r^T * r
        // alpha_denominator  = p^T * A * p, done in two steps
        //step 1, A * p = matA_p_vector:
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "mat-vec multiplication failed");
        //step 2, p^T * (denominator_temp)
        dotProduct(cublasHandle, vectorSize, p_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        
        alpha = alpha_numerator / alpha_denominator;
        neg_alpha = -alpha; // set alpha negative to account for r_k+1 = r_k - alpha*A*p_k

        cublasAXPY(cublasHandle, vectorSize, &alpha, p_vector, 1, bulkdata->d_xvec, 1); // calculate x_k+1, null_vec becomes xvec for this operation

        cublasAXPY(cublasHandle, vectorSize, &neg_alpha, matA_p_vector, 1, residualVector, 1); // calculate r_k+1

        // Compute the L2 (Lebesgue, Euclidean) norm of the residual vector and input b-vector
        //euclideanNorm(gridSize, blockSize, residualVector, d_result, &computedNorm, vectorSize);
        //cublasDnrm2(cublasHandle, vectorSize, residualVector, 1, &computedNorm);
        e_norm(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // euclidean norm

        #ifdef OUTPUT_DATA
            iteration_array[iteration] = (computedNorm / b_norm); // append to convergence array for graphing later
            time_array[iteration] = (real)(clock() - start) / CLOCKS_PER_SEC;
        #endif

        // Check convergence and break if threshold met, iterations exceeded, or divergence is detected
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("\nConvergence achieved with norm: %.15f after %d iterations\n", computedNorm, iteration);
            break; // break out of while loop
        }
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            exit(EXIT_FAILURE);
        }
        if (iteration == 0) { // set original norm for divergence criteria
            originalNorm = computedNorm;
        }
        //if (computedNorm >= originalNorm * divergenceThreshold) { // exit failure if divergence detected REMOVE THIS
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

        switch (preconType) {
        case JACOBI:
            Jacobi_Solve <<< gridSize, blockSize >>> (z_vector, L_matrix->d_matC_value, residualVector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
            break;
        case SSOR:
            triangular_solve(cusparseHandle, matL, vecZ, vecRes, vecTempA, spSVforward, spSVbackward); // solve M*z_(k+1) = r_(k+1) for z with forward backwards solve
            break;
        }

        dotProduct(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_numerator); // beta_numerator = r_k+1^T * r_k+1
        cudaDeviceSynchronize();
        beta = beta_numerator / alpha_numerator; // alpha_numerator = beta_denominator, we can skip a calculation and an assignment by using alpha_numerator directly

        //calculate p_k+1 = r_k+1 - beta*p_k
        inPlace_scaledVectorAdd <<< gridSize, blockSize >>> (p_vector, z_vector, beta, vectorSize);

        iteration++; // count iterations to prevent endless loop
        #ifdef LARGE_PROFILING
        if (iteration >= 50) {
            exit(EXIT_SUCCESS);
        }
        #endif
    }
    #ifdef PROFILING
        nvtxRangePop(); // End profiling
        cudaProfilerStop();  // Stop profiling
    #endif
    // copy result from device to host
    checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(real), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");

    // destroy handles and free memory
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matL);
    cusparseDestroyDnVec(vecinput);
    cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vec_MatA_P_desc);
    cusparseDestroyDnVec(vecZ);
    cusparseDestroyDnVec(vecRes);
    cusparseDestroyDnVec(vecTempA);

    // free temporary buffers
    cudaFree(dBuffer);
    cudaFree(b_forward);
    cudaFree(b_backward);
    cusparseSpSV_destroyDescr(spSVforward);
    cusparseSpSV_destroyDescr(spSVbackward);

    cudaFree(residualVector);
    cudaFree(a_vector);
    cudaFree(p_vector);
    cudaFree(matA_p_vector);
    cudaFree(z_vector);


    cudaFree(L_matrix->d_matC_row);
    cudaFree(L_matrix->d_matC_col);
    cudaFree(L_matrix->d_matC_value);
    cudaFree(L_matrix->device_matC_csrRowOffsets);

    free(L_matrix->matrix->row);
    free(L_matrix->matrix->col);
    free(L_matrix->matrix->value);
    free(L_matrix->matrix); // Free the matrix struct itsef

    free(L_matrix);

    #ifdef OUTPUT_DATA
        saveConvergenceValuesToFile(filename, iteration_array, time_array, iteration+1);
        free(iteration_array);
        free(time_array);
    #endif

    printf("\n------end PCG method------\n");
    return iteration;
}