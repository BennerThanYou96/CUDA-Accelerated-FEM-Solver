//#include "PCG_Method.h"
//
//void PCG_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
//    // create cuSparse variables, these are essentially copies of our matrix/vector data used for cuSparse functions
//    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
//    cusparseSpMatDescr_t matDiag; // only needed for SSOR, but we have to pass it into triangular solve regardless
//    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecinput points to null_vec, vecoutput points to host_result_vector.
//    cusparseDnVecDescr_t vecP, vec_MatA_P_desc; // used to create descriptors pointing to arrays
//    cusparseDnMatDescr_t vecZ_asMat; // vecZ needed for PCG
//    cusparseDnMatDescr_t vecRes_asMat; // Dense matrix format needed for forward backwards solve function (cusparseSpSM_solve)
//    cusparseDnMatDescr_t vecTempA_asMat; // cusparse descriptor for temporary variable
//
//    size_t bufferSize = 0; // cuSparse buffer variables
//    void* dBuffer = NULL;
//
//    double computedNorm, convergenceTolerance = 1e-9, b_norm; // Variable to hold the computed norm of the residual vector
//    double* residualVector; // save a vector to the GPU to calculate residuals quickly with cublas
//    double* matA_p_vector, * p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
//    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
//    double alpha, beta; // scalar values
//    int vectorSize = bulkdata->matrix->dim; // save size of vector for CUDA, cusparse and cublas functions. Comes up often.
//    double* z_vector; // M * z = r
//    double* a_vector; // vector for temporary variable used for forward-backwards solve
//
//    // define L matrix in gpu memory and create cusparse descriptor, create temporary a variable for triangular solve as well
//    PreconMatrixData* L_matrix = (PreconMatrixData*)malloc(sizeof(PreconMatrixData)); // lower triangular matrix
//    L_matrix->matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // allocate host-side matrix memory
//    cusparseSpMatDescr_t matL; // cusparse descriptor for lower triangular matrix
//
//    printf("\n------begin PCG method------\n");
//    // create A-matrix and buffer cusparse descriptors, vecinput and vecoutput just used for buffer size definition
//    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);
//
//    switch (preconType) { // select preconditioner
//    case JACOBI:
//        printf("\nInitializing Jacobi Preconditioner\n");
//        jacobi_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
//        break;
//    case SSOR:
//        printf("\nInitializing SSOR Preconditioner\n"); 
//        SSOR_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL); // preconMatrixC is actually the matrix (D+L)*sqrt(D^-1) for the SSOR preconditioner
//        break;
//    default:
//        printf("\nUnknown Preconditioner\n");
//        exit(EXIT_FAILURE);
//    }
//    cudaDeviceSynchronize();
//
//    printf("MADE HERE1 %d\n", vectorSize);
//    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate residualVector");
//    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
//    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector");
//    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(double)), "Failed to allocate z_vector"); // intiialize z_vector
//    checkCudaError(cudaMalloc(&a_vector, vectorSize * sizeof(double)), "Failed to allocate a_vector"); // intiialize a_vector
//    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(double)), "Failed to initialize xvec"); // reset xvec from any previous solutions!
//    cusparseCreateDnMat(&vecTempA_asMat, vectorSize, 1, vectorSize, a_vector, CUDA_R_64F, CUSPARSE_ORDER_COL); // used for cusparse functions which require dense matrix
//    cusparseCreateDnMat(&vecZ_asMat, vectorSize, 1, vectorSize, z_vector, CUDA_R_64F, CUSPARSE_ORDER_COL);
//    cusparseCreateDnMat(&vecRes_asMat, vectorSize, 1, vectorSize, residualVector, CUDA_R_64F, CUSPARSE_ORDER_COL);
//
//    // residualVector = r = b - A*x
//    // assume x0 = 0, therefore r0 = b
//    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector"); // THIS IS THE PROBLEM LINE!!!!!!!!!!
//
//    //test_triangular_solve(a_vector, residualVector, vectorSize, cusparseHandle, matL, vecZ_asMat, vecRes_asMat, vecTempA_asMat); // solve M*z = r for z with forward backwards solve
//    triangular_solve(cusparseHandle, matL, vecZ_asMat, vecRes_asMat, vecTempA_asMat); // solve M*z = r for z with forward backwards solve
//    //solveSparseTriangularSystem(cusparseHandle, matL, vecTempA_asMat, vecRes_asMat);
//    double* temp = (double*)malloc(vectorSize * sizeof(double));
//    cudaMemcpy(temp, a_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//    printf("OUTSIDE TEST:\n");
//    for (int i = 0; i < 4; i++) {
//        printf("%lf\n", temp[i]);
//        /*if (isinf(temp[i])) {
//            printf("Found INF at index %d\n", i);
//        }*/
//    }
//    printf("\nMADE HERE3\n");
//    exit(EXIT_SUCCESS);
//    
//    checkCudaError(cudaMemcpy(p_vector, z_vector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector");
//    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // intermediate variable, initialize to 0 for first call
//    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
//    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, vectorSize, matA_p_vector, CUDA_R_64F), "matA_p_vector descriptor fail");
//    
//    // temp variables for while loop
//    double alpha_numerator, alpha_denominator, beta_numerator, beta_denominator;
//    int iteration = 0, itermax = 100000;
//    double neg_alpha;
//    double one = 1.0;
//
//    cublasDnrm2(cublasHandle, vectorSize, bulkdata->d_bvector, 1, &b_norm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))
//
//    while (1) {
//        cudaMemcpy(temp, p_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//        printf("FIRST: ");
//        for (int i = 0; i < 3; i++) {
//            printf("%lf, ", temp[i]);
//        }
//        printf("\n");
//        if (iteration > 5) {
//            exit(EXIT_SUCCESS);
//        }
//        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &alpha_numerator); // alpha_numerator = r^T * r
//        // alpha_denominator  = p^T * A * p, done in two steps
//        //step 1, A * p = matA_p_vector:
//        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "mat-vec multiplication failed");
//        //step 2, p^T * (denominator_temp)
//        cublasDdot(cublasHandle, vectorSize, p_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
//        cudaDeviceSynchronize();
//        alpha = alpha_numerator / alpha_denominator;
//        neg_alpha = -alpha; // set alpha negative to account for r_k+1 = r_k - alpha*A*p_k
//
//        cublasDaxpy(cublasHandle, vectorSize, &alpha, p_vector, 1, bulkdata->d_xvec, 1); // calculate x_k+1, null_vec becomes xvec for this operation
//
//        // define beta_denominator before updating vector r_k to r_(k+1)
//        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_denominator); // beta_denominator = r_k^T * r_k
//
//        cublasDaxpy(cublasHandle, vectorSize, &neg_alpha, matA_p_vector, 1, residualVector, 1); // calculate r_k+1
//        cudaMemcpy(temp, matA_p_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
//        
//        // Compute the L2 (Lebesgue, Euclidean) norm of the residual vector and input b-vector
//        checkCublasError(cublasDnrm2(cublasHandle, vectorSize, residualVector, 1, &computedNorm), "Norm calculation failed"); // handle, vector size, input vector, stride, output value (norm)
//
//        // Check convergence and break if threshold met
//        cudaDeviceSynchronize();
//        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
//            printf("Convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
//            break; // break out of while loop
//        }
//
//        triangular_solve(cusparseHandle, matL, vecZ_asMat, vecRes_asMat, vecTempA_asMat); // solve M*z_(k+1) = r_(k+1) for z with forward backwards solve
//
//        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_numerator); // beta_numerator = r_k+1^T * r_k+1
//        cudaDeviceSynchronize();
//        beta = beta_numerator / beta_denominator;
//
//        // calculate p_k+1, requires two steps due to form p_k+1 = r_k+1 - beta*p_k
//        cublasDscal(cublasHandle, vectorSize, &beta, p_vector, 1);
//        cublasDaxpy(cublasHandle, vectorSize, &one, z_vector, 1, p_vector, 1);
//
//        iteration++; // count iterations to prevent endless loop
//        if (iteration > itermax) { // exit failure if maxiterations met
//            printf("Max iterations of %d reached!", itermax);
//            exit(EXIT_FAILURE);
//        }
//        printf("Iteration: %d   Norm: %lf\n", iteration,computedNorm);
//    }
//    // copy result from device to host
//    checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");
//
//    // destroy handles and free memory
//    cusparseDestroySpMat(matA);
//    cusparseDestroySpMat(matL);
//    cusparseDestroyDnVec(vecinput);
//    cusparseDestroyDnVec(vecoutput);
//    cusparseDestroyDnVec(vecP);
//    cusparseDestroyDnVec(vec_MatA_P_desc);
//    cusparseDestroyDnMat(vecZ_asMat);
//    cusparseDestroyDnMat(vecRes_asMat);
//    cusparseDestroyDnMat(vecTempA_asMat);
//
//    if (dBuffer) {
//        cudaFree(dBuffer);       // Free temporary buffer
//    }
//    cudaFree(residualVector);
//    cudaFree(p_vector);
//    cudaFree(matA_p_vector);
//    cudaFree(z_vector);
//
//    cudaFree(L_matrix->d_matC_value);
//    cudaFree(L_matrix->d_matC_row);
//    cudaFree(L_matrix->d_matC_col);
//    cudaFree(L_matrix->device_matC_csrRowOffsets);
//
//    free(L_matrix->matrix->row);
//    free(L_matrix->matrix->col);
//    free(L_matrix->matrix->value);
//    free(L_matrix->matrix); // Free the matrix struct itself
//
//    free(L_matrix);
//    // make sure to delete preconMatrix struct and data, or move preconMatrix creation outside of method call 
//    // as we might need it elsewhere. Check other methods to determine if preconmatrix will be of same format as with PCG.
//
//    printf("\n------end PCG method------\n");
//}

#include "PCG_Method.h"

void PCG_Method(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, FEAData* bulkdata, Preconditioner preconType) {
    // create cuSparse variables, these are essentially copies of our matrix/vector data used for cuSparse functions
    cusparseSpMatDescr_t matA; // this is the matrix read from file, does not change
    cusparseSpMatDescr_t matDiag; // only needed for SSOR, but we have to pass it into triangular solve regardless
    cusparseDnVecDescr_t vecinput, vecoutput; // These used to create the buffersize. vecinput points to null_vec, vecoutput points to host_result_vector.
    cusparseDnVecDescr_t vecP, vec_MatA_P_desc; // used to create descriptors pointing to arrays
    cusparseDnVecDescr_t vecZ; // vecZ needed for PCG
    cusparseDnVecDescr_t vecRes; // Dense matrix format needed for forward backwards solve function (cusparseSpSM_solve)
    cusparseDnVecDescr_t vecTempA; // cusparse descriptor for temporary variable

    size_t bufferSize = 0; // cuSparse buffer variables
    void* dBuffer = NULL;

    double computedNorm, convergenceTolerance = 1e-9, b_norm; // Variable to hold the computed norm of the residual vector
    double* residualVector; // save a vector to the GPU to calculate residuals quickly with cublas
    double* matA_p_vector, * p_vector; // temporary vector for calculations of alpha_denominator and p-vector, both used to create descriptors
    double cs_alpha = 1.0, cs_beta = 0.0; // standard multiplication (y = A * x = alpha * A * x + beta * y), for cusparse functions
    double alpha, beta; // scalar values
    int vectorSize = bulkdata->matrix->dim; // save size of vector for CUDA, cusparse and cublas functions. Comes up often.
    double* z_vector; // M * z = r
    double* a_vector; // vector for temporary variable used for forward-backwards solve

    // define L matrix in gpu memory and create cusparse descriptor, create temporary a variable for triangular solve as well
    PreconMatrixData* L_matrix = (PreconMatrixData*)malloc(sizeof(PreconMatrixData)); // lower triangular matrix
    L_matrix->matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // allocate host-side matrix memory
    cusparseSpMatDescr_t matL; // cusparse descriptor for lower triangular matrix

    printf("\n------begin PCG method------\n");
    // create A-matrix and buffer cusparse descriptors, vecinput and vecoutput just used for buffer size definition
    initialize_cusparse_descriptors(bulkdata, cusparseHandle, &matA, &vecinput, &vecoutput, cs_alpha, cs_beta, &dBuffer, &bufferSize);

    switch (preconType) { // select preconditioner
    case JACOBI:
        printf("\nInitializing Jacobi Preconditioner\n");
        jacobi_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL);
        break;
    case SSOR:
        printf("\nInitializing SSOR Preconditioner\n");
        SSOR_preconditioner(cusparseHandle, bulkdata, L_matrix, &matL); // preconMatrixC is actually the matrix (D+L)*sqrt(D^-1) for the SSOR preconditioner
        break;
    default:
        printf("\nUnknown Preconditioner\n");
        exit(EXIT_FAILURE);
    }
    cudaDeviceSynchronize();

    printf("MADE HERE1 %d\n", vectorSize);
    checkCudaError(cudaMalloc(&residualVector, vectorSize * sizeof(double)), "Failed to allocate residualVector");
    checkCudaError(cudaMalloc(&p_vector, vectorSize * sizeof(double)), "Failed to allocate p_vector");
    checkCudaError(cudaMalloc(&matA_p_vector, vectorSize * sizeof(double)), "Failed to allocate matA_p_vector");
    checkCudaError(cudaMalloc(&z_vector, vectorSize * sizeof(double)), "Failed to allocate z_vector"); // intiialize z_vector
    checkCudaError(cudaMalloc(&a_vector, vectorSize * sizeof(double)), "Failed to allocate a_vector"); // intiialize a_vector
    checkCudaError(cudaMemset(bulkdata->d_xvec, 0, vectorSize * sizeof(double)), "Failed to initialize xvec"); // reset xvec from any previous solutions!
    checkCusparseError(cusparseCreateDnVec(&vecTempA, vectorSize, a_vector, CUDA_R_64F), "p_vector descriptor fail"); // used for cusparse functions which require dense matrix
    checkCusparseError(cusparseCreateDnVec(&vecZ, vectorSize, z_vector, CUDA_R_64F), "vecZ descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vecRes, vectorSize, residualVector, CUDA_R_64F), "vecRes descriptor fail");

    // residualVector = r = b - A*x
    // assume x0 = 0, therefore r0 = b
    checkCudaError(cudaMemcpy(residualVector, bulkdata->d_bvector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to residualVector"); // THIS IS THE PROBLEM LINE!!!!!!!!!!

    //test_triangular_solve(a_vector, residualVector, vectorSize, cusparseHandle, matL, vecZ_asMat, vecRes_asMat, vecTempA_asMat); // solve M*z = r for z with forward backwards solve
    triangular_solve2(cusparseHandle, matL, vecZ, vecRes, vecTempA); // solve M*z = r for z with forward backwards solve
    //solveSparseTriangularSystem(cusparseHandle, matL, vecTempA_asMat, vecRes_asMat);
    double* temp = (double*)malloc(vectorSize * sizeof(double));
    cudaMemcpy(temp, a_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
    printf("OUTSIDE TEST:\n");
    for (int i = 0; i < 4; i++) {
        printf("%lf\n", temp[i]);
        /*if (isinf(temp[i])) {
            printf("Found INF at index %d\n", i);
        }*/
    }
    printf("\nMADE HERE3\n");
    //exit(EXIT_SUCCESS);

    checkCudaError(cudaMemcpy(p_vector, z_vector, vectorSize * sizeof(double), cudaMemcpyDeviceToDevice), "Failed to copy to p_vector");
    checkCudaError(cudaMemset(matA_p_vector, 0, vectorSize * sizeof(double)), "Failed to initialize matA_p_vector"); // intermediate variable, initialize to 0 for first call
    checkCusparseError(cusparseCreateDnVec(&vecP, vectorSize, p_vector, CUDA_R_64F), "p_vector descriptor fail");
    checkCusparseError(cusparseCreateDnVec(&vec_MatA_P_desc, vectorSize, matA_p_vector, CUDA_R_64F), "matA_p_vector descriptor fail");

    // temp variables for while loop
    double alpha_numerator, alpha_denominator, beta_numerator, beta_denominator;
    int iteration = 0, itermax = 100000;
    double neg_alpha;
    double one = 1.0;

    cublasDnrm2(cublasHandle, vectorSize, bulkdata->d_bvector, 1, &b_norm); // calculate norm of b-vector, never changes (handle, vector size, input vector, stride, output value (b_norm))

    while (1) {
        cudaMemcpy(temp, p_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);
        printf("FIRST: ");
        for (int i = 0; i < 3; i++) {
            printf("%lf, ", temp[i]);
        }
        printf("\n");
        if (iteration > 5) {
            exit(EXIT_SUCCESS);
        }
        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &alpha_numerator); // alpha_numerator = r^T * r
        // alpha_denominator  = p^T * A * p, done in two steps
        //step 1, A * p = matA_p_vector:
        checkCusparseError(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &cs_alpha, matA, vecP, &cs_beta, vec_MatA_P_desc, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer), "mat-vec multiplication failed");
        //step 2, p^T * (denominator_temp)
        cublasDdot(cublasHandle, vectorSize, p_vector, 1, matA_p_vector, 1, &alpha_denominator); // defines alpha denominator
        cudaDeviceSynchronize();
        alpha = alpha_numerator / alpha_denominator;
        neg_alpha = -alpha; // set alpha negative to account for r_k+1 = r_k - alpha*A*p_k

        cublasDaxpy(cublasHandle, vectorSize, &alpha, p_vector, 1, bulkdata->d_xvec, 1); // calculate x_k+1, null_vec becomes xvec for this operation

        // define beta_denominator before updating vector r_k to r_(k+1)
        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_denominator); // beta_denominator = r_k^T * r_k

        cublasDaxpy(cublasHandle, vectorSize, &neg_alpha, matA_p_vector, 1, residualVector, 1); // calculate r_k+1
        cudaMemcpy(temp, matA_p_vector, (vectorSize) * sizeof(double), cudaMemcpyDeviceToHost);

        // Compute the L2 (Lebesgue, Euclidean) norm of the residual vector and input b-vector
        checkCublasError(cublasDnrm2(cublasHandle, vectorSize, residualVector, 1, &computedNorm), "Norm calculation failed"); // handle, vector size, input vector, stride, output value (norm)

        // Check convergence and break if threshold met
        cudaDeviceSynchronize();
        if ((computedNorm / b_norm) < convergenceTolerance) { // ||r|| / ||b_vector|| < convergenceTolerance
            printf("Convergence achieved with norm: %lf after %d iterations\n", computedNorm, iteration);
            break; // break out of while loop
        }

        triangular_solve2(cusparseHandle, matL, vecZ, vecRes, vecTempA); // solve M*z_(k+1) = r_(k+1) for z with forward backwards solve

        cublasDdot(cublasHandle, vectorSize, residualVector, 1, z_vector, 1, &beta_numerator); // beta_numerator = r_k+1^T * r_k+1
        cudaDeviceSynchronize();
        beta = beta_numerator / beta_denominator;

        // calculate p_k+1, requires two steps due to form p_k+1 = r_k+1 - beta*p_k
        cublasDscal(cublasHandle, vectorSize, &beta, p_vector, 1);
        cublasDaxpy(cublasHandle, vectorSize, &one, z_vector, 1, p_vector, 1);

        iteration++; // count iterations to prevent endless loop
        if (iteration > itermax) { // exit failure if maxiterations met
            printf("Max iterations of %d reached!", itermax);
            exit(EXIT_FAILURE);
        }
        printf("Iteration: %d   Norm: %lf\n", iteration, computedNorm);
    }
    // copy result from device to host
    checkCudaError(cudaMemcpy(bulkdata->host_result_vector, bulkdata->d_xvec, bulkdata->matrix->dim * sizeof(double), cudaMemcpyDeviceToHost), "Failed to copy final result to host_result_vector");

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

    if (dBuffer) {
        cudaFree(dBuffer);       // Free temporary buffer
    }
    cudaFree(residualVector);
    cudaFree(p_vector);
    cudaFree(matA_p_vector);
    cudaFree(z_vector);

    cudaFree(L_matrix->d_matC_value);
    cudaFree(L_matrix->d_matC_row);
    cudaFree(L_matrix->d_matC_col);
    cudaFree(L_matrix->device_matC_csrRowOffsets);

    free(L_matrix->matrix->row);
    free(L_matrix->matrix->col);
    free(L_matrix->matrix->value);
    free(L_matrix->matrix); // Free the matrix struct itself

    free(L_matrix);
    // make sure to delete preconMatrix struct and data, or move preconMatrix creation outside of method call 
    // as we might need it elsewhere. Check other methods to determine if preconmatrix will be of same format as with PCG.

    printf("\n------end PCG method------\n");
}