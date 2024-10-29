#include "Preconditioned_BiCGSTAB_Method.h"

void Preconditioned_BiCGSTAB_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecX points to null_vec, vecY points to host_result_vector.
    cusparseDnVecDescr_t vecP, vecV, vecT, vecS; // used to create descriptors pointing to arrays
    cusparseDnMatDescr_t vecY_asMat; // cusparse descriptor for temporary variable
    cusparseDnMatDescr_t vecZ_asMat; // cusparse descriptor for temporary variable
    cusparseDnMatDescr_t vecS_asMat, vecT_asMat, vecKS_asMat, vecKT_asMat, vecP_asMat;
    cusparseDnMatDescr_t vecRes_asMat; // residual vector in matrix format
    cusparseDnMatDescr_t vecTempA_asMat; // cusparse descriptor for temporary variable
    cusparseDnVecDescr_t vecY;
    cusparseDnVecDescr_t vecZ;
    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    double computedNorm, convergenceTolerance = 1e-9, b_norm; // Variables to hold the computed norm of the residual vector
    double* residualVector, * r_hat_vector; // save a vector to the GPU to calculate residuals quickly with cublas, and r_hat which is constant vector copy of r0 = b
    double* v_vector, * p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    double alpha, beta, omega, rho, rho_plus_one; // scalar values
    double* s_vector, * t_vector; // defined in BiCGSTAB method
    int vectorSize = bulkdata->matrix->dim; // save size of vector for fucntions. Comes up often.
    double* h_vector; // used as intermediate variable in BiCGSTAB method
    double* y_vector; // used as intermediate variable in preconditioned BiCGSTAB method
    double* z_vector; // used as intermediate variable in preconditioned BiCGSTAB method
    double* a_vector; // vector for temporary variable used for forward-backwards solve
    double* ks_vector, *kt_vector; // used for omega variable definition, forwards-only triangular solve used

    // define L matrix in gpu memory and create cusparse descriptor, create temporary a variable for triangular solve as well
    PreconMatrixData* L_matrix = (PreconMatrixData*)malloc(sizeof(PreconMatrixData)); // lower triangular matrix
    L_matrix->matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // allocate host-side matrix memory
    cusparseSpMatDescr_t matL; // cusparse descriptor for lower triangular matrix

    // create matrix and buffer cusparse descriptors
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    printf("\n------begin Preconditioned BiCGSTAB method------\n");

    switch (preconType) { // select preconditioner
    case JACOBI:
        printf("\nInitializing Jacobi Preconditioner\n");
        jacobi_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
        //create_L_mat(cusparseHandle, &matL, L_matrix, preconMatrixC); // create lower triangular matrix
        break;
    case SSOR:
        // preconMatrixC is actually the matrix (D+L)*sqrt(D^-1) for the SSOR preconditioner
        printf("\nInitializing SSOR Preconditioner\n");
        SSOR_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
        break;
    default:
        printf("\nUnknown Preconditioner\n");
        exit(EXIT_FAILURE);
    }
    
    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate deviceResidualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&v_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector"); // temporary variable for A*p
    checkCudaError(cudaMalloc(&r_hat_vector, vectorSize * sizeof(double)), "Failed to initialize r_hat_vector"); // constant vector, copy of r0
    checkCudaError(cudaMalloc(&s_vector, vectorSize * sizeof(double)), "Failed to initialize s_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(double)), "Failed to initialize z_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&t_vector, vectorSize * sizeof(double)), "Failed to initialize t_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&h_vector, vectorSize * sizeof(double)), "Failed to initialize h_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&ks_vector, vectorSize * sizeof(double)), "Failed to initialize ks_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&kt_vector, vectorSize * sizeof(double)), "Failed to initialize kt_vector"); // defined in BiCGSTAB method
    checkCudaError(cudaMalloc(&a_vector, vectorSize * sizeof(double)), "Failed to allocate a_vector"); // intiialize a_vector
    checkCudaError(cudaMalloc(&y_vector, vectorSize * sizeof(double)), "Failed to allocate y_vector"); // intiialize a_vector
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(double)), "Failed to initialize xvec"); // reset xvec from any previous solutions!

    checkCusparseError(cusparseCreateDnMat(&vecTempA_asMat, vectorSize, 1, vectorSize, a_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecTempA_asMat descriptor failed"); // used for cusparse functions which require dense matrix
    checkCusparseError(cusparseCreateDnMat(&vecY_asMat, vectorSize, 1, vectorSize, y_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecY_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecZ_asMat, vectorSize, 1, vectorSize, z_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecZ_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecS_asMat, vectorSize, 1, vectorSize, s_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecS_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecT_asMat, vectorSize, 1, vectorSize, t_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecT_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecKS_asMat, vectorSize, 1, vectorSize, ks_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecKS_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecKT_asMat, vectorSize, 1, vectorSize, kt_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecKT_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecRes_asMat, vectorSize, 1, vectorSize, residualVector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecRes_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnMat(&vecP_asMat, vectorSize, 1, vectorSize, p_vector, CUDA_R_64F, CUSPARSE_ORDER_COL), "vecP_asMat descriptor failed");
    checkCusparseError(cusparseCreateDnVec(&vecY, vectorSize, y_vector, CUDA_R_64F), "vecY descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecZ, vectorSize, z_vector, CUDA_R_64F), "vecZ descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecV, vectorSize, v_vector, CUDA_R_64F), "matA_p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecT, vectorSize, t_vector, CUDA_R_64F), "vecT descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecS, vectorSize, s_vector, CUDA_R_64F), "vecS descriptor fail");

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b and p0 = r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector");
    checkCudaError(cudaMemcpy(p_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector"); // p0 = r0 = b
    checkCudaError(cudaMemcpy(r_hat_vector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to r_hat"); // p0 = r0 = r_hat = b

    checkCudaError(cudaMemset(v_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // initialize to 0 for first call

    // temp variables for while loop
    double alpha_denominator, omega_numerator, omega_denominator;
    int iteration = 0, itermax = 10000;
    double neg_alpha, neg_omega;
    double one = 1.0;

    // CUDA configuration parameters
    dim3 blockSize(CUDA_BLOCK_SIZE);
    dim3 gridSize((vectorSize + blockSize.x - 1) / blockSize.x);

    cublasDnrm2(cublasHandle, bulkdata->matrix->dim, bulkdata->d_bvector, 1, &b_norm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
    cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, residualVector, 1, &rho); // alpha_numerator = r^T * r

    while (1) {
        // this works but badly when using vecRes_asMat instead of vecP_asMat, even though vecRes_asMat is completely wrong!
        triangular_solve2(cusparseHandle, matL, vecY_asMat, vecP_asMat, vecTempA_asMat); // solve M*y = r for y with forward backwards solve, M = L*L^T
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecY, &cs_beta, vecV, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*p mat-vec multiplication failed"); // v = A * y

        cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, v_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = rho / alpha_denominator;
        neg_alpha = -alpha;

        scaledVectorAdd <<< gridSize, blockSize >>> (h_vector, bulkdata->d_xvec, y_vector, alpha, vectorSize); // h = x + alpha*y
        scaledVectorAdd <<< gridSize, blockSize >>> (s_vector, residualVector, v_vector, neg_alpha, vectorSize); // s = r - alpha*v
        cublasDnrm2(cublasHandle, vectorSize, s_vector, 1, &computedNorm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))

        // Check convergence and break if threshold met
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("S-Vector convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            // copy result from device to host
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, h_vector, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");

            break; // break out of while loop
        }
        
        triangular_solve2(cusparseHandle, matL, vecZ_asMat, vecS_asMat, vecTempA_asMat); // solve M*z = s for y with forward backwards solve, M = L*L^T

        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecZ, &cs_beta, vecT, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "A*z mat-vec multiplication failed"); // t = A*z

        solveSparseTriangularSystem(cusparseHandle, matL, vecKS_asMat, vecS_asMat); // K * x = s
        solveSparseTriangularSystem(cusparseHandle, matL, vecKT_asMat, vecT_asMat); // K * x = t

        cublasDdot(cublasHandle, vectorSize, kt_vector, 1, ks_vector, 1, &omega_numerator); // defines omega denominator
        cublasDdot(cublasHandle, vectorSize, kt_vector, 1, kt_vector, 1, &omega_denominator); // defines omega denominator
        cudaDeviceSynchronize();

        omega = omega_numerator / omega_denominator;
        neg_omega = -omega;
    
        scaledVectorAdd <<< gridSize, blockSize >>> (bulkdata->d_xvec, h_vector, z_vector, omega, vectorSize); // x = h + omega * z
        scaledVectorAdd <<< gridSize, blockSize >>> (residualVector, s_vector, t_vector, neg_omega, vectorSize); // r = s - omega * t

        cublasDnrm2(cublasHandle, vectorSize, residualVector, 1, &computedNorm); // calculate norm of residual vector
        cublasDdot(cublasHandle, vectorSize, r_hat_vector, 1, residualVector, 1, &rho_plus_one); // calculate rho_(k+1) before cudaDeviceSynchronize call

        // Check convergence and break if threshold met
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("Residual convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            // copy result from device to host
            checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");

            break; // break out of while loop
        }

        beta = (alpha / omega) * (rho_plus_one / rho);
        rho = rho_plus_one; // update rho for next iteration

        compute_p <<< gridSize, blockSize >>> (p_vector, residualVector, v_vector, beta, omega, vectorSize); // p_(k+1) = r_k + beta*(p_k - omega * v_k)
        
        iteration++; // count iterations to prevent endless loop
        if (iteration == itermax) { // exit failure if maxiterations met
            printf("\nMax iterations of %d reached!\n", iteration);
            exit(EXIT_FAILURE);
        }
        printf("Iteration: %d   Norm: %lf\n", iteration, computedNorm);
    }

    /*double* temp = (double*)malloc(3 * sizeof(double));
    cudaMemcpy(temp, bulkdata->d_xvec, (3) * sizeof(double), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 3; i++) {
        printf("%lf\n", temp[i]);
    }
    exit(EXIT_FAILURE);*/

    // destroy handles and free memory
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matL);
    cusparseDestroyDnVec(vecinput);
    cusparseDestroyDnVec(vecoutput);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecV);
    cusparseDestroyDnMat(vecY_asMat);
    cusparseDestroyDnMat(vecRes_asMat);
    cusparseDestroyDnMat(vecTempA_asMat);
    cusparseDestroyDnMat(vecKS_asMat);
    cusparseDestroyDnMat(vecKT_asMat);
    cusparseDestroyDnMat(vecS_asMat);
    cusparseDestroyDnMat(vecT_asMat);

    if (dBuffer) {
        cudaFree(dBuffer);       // Free temporary buffer
    }
    cudaFree(residualVector);
    cudaFree(p_vector);
    cudaFree(v_vector);
    printf("\n------end Preconditioned BiCGSTAB method------\n");
}
