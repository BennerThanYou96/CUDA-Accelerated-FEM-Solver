#include <Preconditioned_BiCGSTAB_Method.h>

void create_r_hat(real* r_hat_vector, int vectorSize) {
    real* vector = (real*)malloc(vectorSize * sizeof(real));
    if (vector == NULL) {
        perror("Failed to allocate random r_hat memory");
        exit(EXIT_FAILURE);
    }

    // Seed the random number generator
    srand((unsigned int)time(NULL));

    // Fill the vector with random reals between -1 and 1
    for (int i = 0; i < vectorSize; i++) {
        vector[i] = ((real)rand() / RAND_MAX) * 2.0 - 1.0;
    }
    checkCudaError(cudaMemcpy(r_hat_vector, vector, vectorSize * sizeof(real), cudaMemcpyHostToDevice), "Failed to copy to r_hat"); // p0 = r0 = r_hat = b
    free(vector);
}

int Preconditioned_BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecX points to null_vec, vecY points to host_result_vector.
    cusparseDnVecDescr_t vecP, vecV, vecT, vecS; // used to create descriptors pointing to arrays
    cusparseDnVecDescr_t vecY; // cusparse descriptor for temporary variable
    cusparseDnVecDescr_t vecZ; // cusparse descriptor for temporary variable
    cusparseDnVecDescr_t vecKS, vecKT;
    cusparseDnVecDescr_t vecRes; // residual vector in matrix format
    cusparseDnVecDescr_t vecTempA; // cusparse descriptor for temporary variable
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    real computedNorm, convergenceTolerance = 1e-9, b_norm; // Variables to hold the computed norm of the residual vector
    real* res_vec, * r_hat_vector; // save a vector to the GPU to calculate residuals quickly with cublas, and r_hat which is constant vector copy of r0 = b
    real* v_vector, * p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    real cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    real alpha, beta, omega, rho, rho_plus_one; // scalar values
    real* s_vector, * t_vector; // defined in BiCGSTAB method
    int vectorSize = bulkdata->matrix->dim; // save size of vector for fucntions. Comes up often.
    real* h_vector; // used as intermediate variable in BiCGSTAB method
    real* y_vector; // used as intermediate variable in preconditioned BiCGSTAB method
    real* z_vector; // used as intermediate variable in preconditioned BiCGSTAB method
    real* a_vector; // vector for temporary variable used for forward-backwards solve
    real* ks_vector, *kt_vector; // used for omega variable definition, forwards-only triangular solve used
    int iteration_print;

    // define L matrix in gpu memory and create cusparse descriptor, create temporary a variable for triangular solve as well
    PreconMatrixData* L_matrix = (PreconMatrixData*)malloc(sizeof(PreconMatrixData)); // lower triangular matrix
    L_matrix->matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // allocate host-side matrix memory
    cusparseSpMatDescr_t matL; // cusparse descriptor for lower triangular matrix

    size_t bufferSize_forward = 0, bufferSize_backward = 0;
    void* b_forward = nullptr, * b_backward = nullptr, * b_triangular = nullptr;
    cusparseSpSVDescr_t spSVforward = NULL, spSVbackward = NULL, spSVtriangular = NULL;
    cusparseSpSV_createDescr(&spSVtriangular);

    printf("\n------begin Preconditioned BiCGSTAB method------\n");
    // create matrix and buffer cusparse descriptors
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);
    switch (preconType) { // select preconditioner
    case JACOBI:
        printf("\nInitializing Jacobi Preconditioner\n");
        jacobi_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL); // directly creates and stores the inverse of the Jacobi, reduces computations later on
        iteration_print = 1000;
        break;
    case SSOR:
        // preconMatrixC is actually the matrix (D+L)*sqrt(D^-1) for the SSOR preconditioner
        printf("\nInitializing SSOR Preconditioner\n");
        SSOR_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
        cusparseSpSV_createDescr(&spSVforward);
        cusparseSpSV_createDescr(&spSVbackward);
        create_triangular_solve_descriptors(cusparseHandle, spSVforward, bufferSize_forward, &b_forward, spSVbackward, bufferSize_backward, &b_backward, matL, vecRes, vecTempA, vecZ);
        iteration_print = 50;
        break;
    default:
        printf("\nUnknown Preconditioner\n");
        exit(EXIT_FAILURE);
    }
    
    checkCudaError(cudaMalloc(&res_vec, vectorSize * sizeof(real)), "Failed to allocate deviceResidualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(real)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&v_vector, vectorSize * sizeof(real)), "Failed to allocate matA_p_vector"); // temporary variable for A*p
    checkCudaError(cudaMalloc(&r_hat_vector, vectorSize * sizeof(real)), "Failed to initialize r_hat_vector"); // constant vector, copy of r0
    checkCudaError(cudaMalloc(&s_vector, vectorSize * sizeof(real)), "Failed to initialize s_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(real)), "Failed to initialize z_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&t_vector, vectorSize * sizeof(real)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&h_vector, vectorSize * sizeof(real)), "Failed to initialize h_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&ks_vector, vectorSize * sizeof(real)), "Failed to initialize ks_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&kt_vector, vectorSize * sizeof(real)), "Failed to initialize kt_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&a_vector, vectorSize * sizeof(real)), "Failed to allocate a_vector"); // intiialize a_vector
    checkCudaError(cudaMalloc(&y_vector, vectorSize * sizeof(real)), "Failed to allocate y_vector"); // intiialize a_vector

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b and p0 = r0 = b
    checkCudaError(cudaMemcpy(res_vec, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector");
    checkCudaError(cudaMemcpy(p_vector, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // p0 = r0 = b
    checkCudaError(cudaMemcpy(r_hat_vector, bulkdata->d_bvector, vectorSize * sizeof(real), cudaMemcpyDeviceToDevice), "Failed to copy to r_hat"); // p0 = r0 = r_hat = b
    checkCudaError(cudaMemset(v_vector, 0, vectorSize * sizeof(real)), "Failed to initialize matA_p_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(z_vector, 0, vectorSize * sizeof(real)), "Failed to reset z_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(h_vector, 0, vectorSize * sizeof(real)), "Failed to reset h_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(s_vector, 0, vectorSize * sizeof(real)), "Failed to reset s_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(t_vector, 0, vectorSize * sizeof(real)), "Failed to reset t_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(ks_vector, 0, vectorSize * sizeof(real)), "Failed to reset ks_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(kt_vector, 0, vectorSize * sizeof(real)), "Failed to reset kt_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(a_vector, 0, vectorSize * sizeof(real)), "Failed to reset a_vector"); // initialize to 0 for first call
    checkCudaError(cudaMemset(y_vector, 0, vectorSize * sizeof(real)), "Failed to reset y_vector"); // initialize to 0 for first call

    checkCusparseError(cusparseCreateDnVec(&vecTempA, vectorSize, a_vector, CUDA_PRECISION), "vecTempA_asMat descriptor failed"); // used for cusparse functions which require dense matrix
    checkCusparseError(cusparseCreateDnVec(&vecKS, vectorSize, ks_vector, CUDA_PRECISION), "vecKS_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnVec(&vecKT, vectorSize, kt_vector, CUDA_PRECISION), "vecKT_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnVec(&vecRes, vectorSize, res_vec, CUDA_PRECISION), "vecRes_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnVec(&vecY, vectorSize, y_vector, CUDA_PRECISION), "vecY descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecZ, vectorSize, z_vector, CUDA_PRECISION), "vecZ descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_PRECISION), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecV, vectorSize, v_vector, CUDA_PRECISION), "matA_p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecT, vectorSize, t_vector, CUDA_PRECISION), "vecT descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecS, vectorSize, s_vector, CUDA_PRECISION), "vecS descriptor fail");
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(real)), "Failed to reset xvec"); // reset xvec from any previous solutions!

    // temp variables for while loop
    real alpha_denominator, omega_numerator, omega_denominator;
    int iteration = 0, itermax = 100000;
    real neg_alpha, neg_omega;
    real one = 1.0;
    real* d_result;
    cudaMalloc(&d_result, sizeof(real));

    // CUDA kernel configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    // create buffer and analysis for triangular solve function
    checkCusparseError(cusparseSpSV_bufferSize(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecS, vecKS, CUDA_PRECISION, CUSPARSE_SPSV_ALG_DEFAULT, spSVtriangular, &bufferSize), "cuSparse Buffer Error");
    // allocate memory for buffer
    cudaMalloc(&b_triangular, bufferSize);
    // perform analysis for triangular solve
    checkCusparseError(cusparseSpSV_analysis(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecS, vecKS, CUDA_PRECISION, CUSPARSE_SPSV_ALG_DEFAULT, spSVtriangular, b_triangular), "cuSparse Analysis Error");

    printGPUMemoryUsage();

    //create_r_hat(r_hat_vector, vectorSize);
    //euclideanNorm(gridSize, blockSize, residualVector, d_result, &b_norm, vectorSize); // calculate norm of b-vector, never changes
    e_norm(cublasHandle, vectorSize, res_vec, 1, &b_norm); // Euclidean Norm
    dotProduct(cublasHandle, vectorSize, r_hat_vector, 1, res_vec, 1, &rho); // alpha_numerator = r^T * r

#ifdef OUTPUT_DATA
    //char fileSize[] = "86k";
    //char fileSize[] = "250k";
    //char fileSize[] = "500k";
    //char fileSize[] = "1000k";
    char fileSize[] = "2000k";
    //char fileSize[] = "3600k";
    char filename[256];
    char* method;
    switch (preconType) {
    case JACOBI:
        method = "Jacobi";
        break;
    case SSOR:
        method = "SSOR";
        break;
    }

    snprintf(filename, 256, "C:/Users/benne/OneDrive/BA 2/Code/Convergence Data/%s_%sBIC.txt", fileSize, method);
    //snprintf(filename, 256, "%s_%sBIC.txt", fileSize, method);
    real* iteration_array = (real*)malloc(vectorSize * sizeof(real));
    real* time_array = (real*)malloc(vectorSize * sizeof(real));
    clock_t start = clock(), end;
#endif

#ifdef SINGLE_PRECISION
    real eps = 1e-38; // stabilization variable
#else
    real eps = 1e-300;
#endif

    while (1) {
        // step 1
        switch (preconType) {
        case JACOBI:
            Jacobi_Solve <<< gridSize, blockSize >>> (y_vector, L_matrix->d_matC_value, p_vector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
            break;
        case SSOR:
            triangular_solve(cusparseHandle, matL, vecY, vecP, vecTempA, spSVforward, spSVbackward); // solve M*y = r for y with forward backwards solve, M = L*L^T
            break;
        }
        // step 2
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecY, &cs_beta, vecV, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*p mat-vec multiplication failed"); // v = A * y
        // step 3
        dotProduct(cublasHandle, vectorSize, r_hat_vector, 1, v_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = rho / (alpha_denominator+eps);
        neg_alpha = -alpha;
        // step 4
        scaledVectorAdd <<< gridSize, blockSize >>> (h_vector, bulkdata->d_xvec, y_vector, alpha, vectorSize); // h = x + alpha*y
        // step 5
        scaledVectorAdd <<< gridSize, blockSize >>> (s_vector, res_vec, v_vector, neg_alpha, vectorSize); // s = r - alpha*v
        euclideanNorm(gridSize, blockSize, s_vector, d_result, &computedNorm, vectorSize); // calculate norm of s-vector

        #ifdef OUTPUT_DATA
                iteration_array[iteration] = (computedNorm / b_norm); // append to convergence array for graphing later
                time_array[iteration] = (real)(clock() - start) / CLOCKS_PER_SEC;
        #endif

        // step 6, check convergence and break if threshold met
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("S-Vector convergence achieved with norm: %f after %d iterations\n", computedNorm, iteration);
            // copy result from device to host
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, h_vector, bulkdata->matrix->dim * sizeof(real), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");
            break; // break out of while loop
        }
        // step 7
        switch (preconType) {
        case JACOBI:
            Jacobi_Solve <<< gridSize, blockSize >>> (z_vector, L_matrix->d_matC_value, s_vector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
            break;
        case SSOR:
            triangular_solve(cusparseHandle, matL, vecZ, vecS, vecTempA, spSVforward, spSVbackward); // solve M*z = s for y with forward backwards solve, M = L*L^T
            break;
        }
        // step 8
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecZ, &cs_beta, vecT, CUDA_PRECISION, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*z mat-vec multiplication failed"); // t = A*z
        // step 9 (calculate omega)
        switch (preconType) {
        case JACOBI:
            Jacobi_Solve <<< gridSize, blockSize >>> (kt_vector, L_matrix->d_matC_value, t_vector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
            Jacobi_Solve <<< gridSize, blockSize >>> (ks_vector, L_matrix->d_matC_value, s_vector, vectorSize); // solve M*z_(k+1) = r_(k+1) without triangular solve, much faster with simple kernel
            break;
        case SSOR:
            solveSparseTriangularSystem(cusparseHandle, matL, vecKS, vecS, spSVtriangular); // K * x = s
            solveSparseTriangularSystem(cusparseHandle, matL, vecKT, vecT, spSVtriangular); // K * x = t
            break;
        }
        dotProduct(cublasHandle, vectorSize, kt_vector, 1, ks_vector, 1, &omega_numerator); // defines omega denominator
        dotProduct(cublasHandle, vectorSize, kt_vector, 1, kt_vector, 1, &omega_denominator); // defines omega denominator
        cudaDeviceSynchronize();
        omega = omega_numerator / (omega_denominator+eps);
        neg_omega = -omega;
        // step 10
        scaledVectorAdd <<< gridSize, blockSize >>> (bulkdata->d_xvec, h_vector, z_vector, omega, vectorSize); // x = h + omega * z
        // step 11
        scaledVectorAdd <<< gridSize, blockSize >>> (res_vec, s_vector, t_vector, neg_omega, vectorSize); // r = s - omega * t
        // step 13
        dotProduct(cublasHandle, vectorSize, r_hat_vector, 1, res_vec, 1, &rho_plus_one); // calculate rho_(k+1) before cudaDeviceSynchronization in euclidean norm
        // step 12
        euclideanNorm(gridSize, blockSize, res_vec, d_result, &computedNorm, vectorSize); // calculate norm of residual vector

        // Check convergence and break if threshold met, part of step 12
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("Residual convergence achieved with norm: %f after %d iterations\n", computedNorm, iteration);
            // copy result from device to host
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(real), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");
            break; // break out of while loop
        }
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            return -1;
        }
        if (iteration % iteration_print == 0) {
            printf("Iteration: %d   Norm: %f\n", iteration, (computedNorm / b_norm));
        }
        if (isnan(computedNorm)) {
            printf("Error: Norm is NaN! Iteration: %d\n", iteration);
            //return 0;
            return -1;
        }
        // step 14
        beta = (rho_plus_one / (rho + eps)) * (alpha / (omega + eps));
        rho = rho_plus_one; // update rho for next iteration
        // step 15
        compute_p <<< gridSize, blockSize >>> (p_vector, res_vec, v_vector, beta, omega, vectorSize); // p_(k+1) = r_k + beta*(p_k - omega * v_k)
        
        iteration++; // count iterations to prevent endless loop
    }

    // destroy handles and free memory
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matL);
    cusparseDestroyDnVec(vecinput);
    cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecV);
    cusparseDestroyDnVec(vecY);
    cusparseDestroyDnVec(vecRes);
    cusparseDestroyDnVec(vecTempA);
    cusparseDestroyDnVec(vecKS);
    cusparseDestroyDnVec(vecKT);
    cusparseDestroyDnVec(vecS);
    cusparseDestroyDnVec(vecT);

    // free temporary buffers
    cudaFree(dBuffer);
    cudaFree(b_forward);
    cudaFree(b_backward);
    cudaFree(b_triangular);
    cusparseSpSV_destroyDescr(spSVforward);
    cusparseSpSV_destroyDescr(spSVbackward);
    cusparseSpSV_destroyDescr(spSVtriangular);

    cudaFree(res_vec);
    cudaFree(r_hat_vector);
    cudaFree(p_vector);
    cudaFree(v_vector);
    cudaFree(s_vector);
    cudaFree(h_vector);
    cudaFree(y_vector);
    cudaFree(z_vector);
    cudaFree(t_vector);
    cudaFree(a_vector);
    cudaFree(ks_vector);
    cudaFree(kt_vector);

    cudaFree(L_matrix->d_matC_value);
    cudaFree(L_matrix->d_matC_row);
    cudaFree(L_matrix->d_matC_col);
    cudaFree(L_matrix->device_matC_csrRowOffsets);

    free(L_matrix->matrix->row);
    free(L_matrix->matrix->col);
    free(L_matrix->matrix->value);
    free(L_matrix->matrix); // Free the matrix struct itsef

    free(L_matrix);

    #ifdef OUTPUT_DATA
        saveConvergenceValuesToFile(filename, iteration_array, time_array, iteration + 1);
        free(iteration_array);
        free(time_array);
    #endif

    printf("\n------end Preconditioned BiCGSTAB method------\n");
    return iteration;
}
int PBiCGSTABv2(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
    return 0;
}
