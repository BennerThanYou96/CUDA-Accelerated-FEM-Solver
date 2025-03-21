#include <cusolverSp.h> // here instead of in common_includes.h as to eliminate linter complaints
#include <common_includes.h>
#include <host_functions.h>
#include <read_functions.h>
#include <CG_method.h>
#include <PCG_Method.h>
#include <BiCGSTAB_Method.h>
#include <Preconditioned_BiCGSTAB_Method.h>
#include <preconditioners.h> // used for COO sorting before CSR conversion
#include <cuSOLVER_functions.h>
#include <cond_est.h>
#include <JacobiPCG.h>
//
char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/stiffness_matrix_slitted_beam_86k_dof.txt";
char writeFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Binary Test/86k_BinaryFormat.coo";

char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/86k/86kVec.b";
char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/86k/86kMat.coo";

//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallb4.mtx";
//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallmat4.mtx";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/250k/250kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/250k/250kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/500k/500kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/500k/500kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/1000k/1000kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/1000k/1000kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/2000k/2000kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/2000k/2000kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/3600k/3600kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/3600k/3600kMat.coo";

#ifdef CMD
#include <string.h> // required for strcmp
int main(int argc, char* argv[]) {
    if (argc < 4) {
        printf("Usage: %s <Matrix_file> <vector_file> [--CG] [--JacPCG] [--SSORPCG] [--BIC] [--JacobiBIC] [--SSORBIC]\n", argv[0]);
        return EXIT_FAILURE;
    }

    // Parse required arguments
    char* binaryFile = argv[1];
    char* vectorFile = argv[2];

    // Default method flags to off
    int CG = 0, JacPCG = 0, SSORPCG = 0, BIC = 0, JacobiBIC = 0, SSORBIC = 0;

    // Parse optional arguments
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--CG") == 0) {
            CG = 1;
        }
        else if (strcmp(argv[i], "--JacPCG") == 0) {
            JacPCG = 1;
        }
        else if (strcmp(argv[i], "--SSORPCG") == 0) {
            SSORPCG = 1;
        }
        else if (strcmp(argv[i], "--BIC") == 0) {
            BIC = 1;
        }
        else if (strcmp(argv[i], "--JacobiBIC") == 0) {
            JacobiBIC = 1;
        }
        else if (strcmp(argv[i], "--SSORBIC") == 0) {
            SSORBIC = 1;
        }
        else {
            printf("Unknown option: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }

    // Print parsed arguments for debugging
    printf("Matrix file: %s\n", binaryFile);
    printf("Vector file: %s\n", vectorFile);
    printf("Methods: CG=%d, JacPCG=%d, SSORPCG=%d, BIC=%d, JacobiBIC=%d, SSORBIC=%d\n",
        CG, JacPCG, SSORPCG, BIC, JacobiBIC, SSORBIC);
#else
int main() {
    int CG = 0;
    int JacPCG = 1;
    int SSORPCG = 0;
    int BIC = 0;
    int JacobiBIC = 0;
    int SSORBIC = 0;
    
#endif

    int binaryRead = 1;
    int binaryWrite = 0;
    int RCM = 0;
    int RCMsave = 0;
    int estimate_condition_number = 0;

    size_t freeMemStart, freeMemEnd, totalMem;
    cudaMemGetInfo(&freeMemStart, &totalMem);

    clock_t start, end; // timer variables
    cusparseHandle_t cusparseHandle;
    cublasHandle_t cublasHandle;
    cusolverSpHandle_t cusolverHandle;

    cudaStream_t stream;
    cudaStreamCreate(&stream);   // Create a custom stream

    create_handles(&cusparseHandle, &cublasHandle, &cusolverHandle);

    cusparseSetStream(cusparseHandle, stream);
    cublasSetStream(cublasHandle, stream);
    cusolverSpSetStream(cusolverHandle, stream);

    printDeviceInfo(); // print CUDA device info
    printf("Initial device memory state:");
    printGPUMemoryUsage();

#ifdef PROFILING
    cudaProfilerStop();
#endif
#ifdef SINGLE_PRECISION
    printf("USING SINGLE PRECISION\n");
#else
    printf("USING DOUBLE PRECISION\n");
#endif

    FEAData bulkdata; // store all data in a single struct to pass into functions later on
    bulkdata.matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // Allocate matrix struct memorys
    if (bulkdata.matrix == NULL) {
        printf("Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    start = clock();
    if (binaryRead) {
        int err;
        err = coo_from_binary(binaryFile, &bulkdata);
        if (err) {
            printf("Binary read error %d", err);
            exit(EXIT_FAILURE);
        }
        read_b_vector(vectorFile, &bulkdata, binaryRead); // fill vector with data and set matrix dim
        printf("Degrees of freedom: %d, Nonzeros: %d\n\n", bulkdata.matrix->dim, bulkdata.matrix->nonzeros);

        // count number of values in strict lower matrix for SSOR preconditioner
        int strict_lower_mat_count = 0;
        for (int i = 0; i < bulkdata.matrix->nonzeros; i++) {
            if (bulkdata.matrix->row[i] > bulkdata.matrix->col[i]) {
                strict_lower_mat_count++;
            }
        }
        bulkdata.matrix->strict_lower_nnz = strict_lower_mat_count;
    }
    else {
        read_b_vector(vectorFile, &bulkdata, binaryRead); // fill vector with data and set matrix dim
        read_coo_matrix(matrixFile, &bulkdata); // fill matrix with remaining data
        if (binaryWrite) {
            printf("saving binary");
            coo_to_binary(writeFile, &bulkdata);
            printf("binarysaved");
        }
    }

    /*int* temp = bulkdata.matrix->row;
    bulkdata.matrix->row = bulkdata.matrix->col;
    bulkdata.matrix->col = temp;
    char writeFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Benchmark/7800k/7800kMat2.coo";
    coo_to_binary(writeFile, &bulkdata);
    exit(EXIT_SUCCESS);*/

    bulkdata.host_result_vector = (real*)malloc(bulkdata.matrix->dim * sizeof(real)); // allocate memory for result vector
    gpu_memset(&bulkdata); // allocate memory on GPU for standard variables used in all methods
    end = clock();

    printf("Data read completed in %f seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));
    cudaMemGetInfo(&freeMemEnd, &totalMem);
    printf("%.2f MB of GPU memory used, %.2f MB of unallocated GPU memory remaining\n", (freeMemStart - freeMemEnd) / (1024.0 * 1024.0), freeMemEnd / (1024.0 * 1024.0));

    unsigned long long int dim = (unsigned long long int)bulkdata.matrix->dim;
    unsigned long long int result = dim * dim;
    double sparsity = (1.0 - ((double)bulkdata.matrix->nonzeros / (double)result)) * 100.0;
    printf("\nMatrix sparsity %.5f%%\n", sparsity); // determine sparsity. cuSparse library targets matrices with sparsity 70%-99%.

    //Sort the COO matrix by row and column before converting to CSR, required for RCM sort
    start = clock();
    printf("\nSorting matrix and converting to CSR\n");
    sortCOOMatrix(cusparseHandle, bulkdata.matrix->dim, bulkdata.matrix->dim, bulkdata.matrix->nonzeros, bulkdata.d_mat_row, bulkdata.d_mat_col, bulkdata.d_mat_value);
    end = clock();
    printf("COO sorting completed in %f seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));
    start = clock();
    checkCusparseError(cusparseXcoo2csr(cusparseHandle, bulkdata.d_mat_row, bulkdata.matrix->nonzeros, bulkdata.matrix->dim, bulkdata.device_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
    end = clock();
    printf("CSR conversion completed in %f seconds\n\n\n", ((double)(end - start) / CLOCKS_PER_SEC));

    if (RCM) {
        printf("Applying reverse Cuthill-McKee algorithm\n");
        RCM_sort(cusparseHandle, cusolverHandle, &bulkdata, RCMsave);
        printf("Reverse Cuthill-McKee algorithm complete. Converting to CSR.\n");

        // re-sort the newly reordered matrix and create new CSR index array
        sortCOOMatrix(cusparseHandle, bulkdata.matrix->dim, bulkdata.matrix->dim, bulkdata.matrix->nonzeros, bulkdata.d_mat_row, bulkdata.d_mat_col, bulkdata.d_mat_value);
        checkCusparseError(cusparseXcoo2csr(cusparseHandle, bulkdata.d_mat_row, bulkdata.matrix->nonzeros, bulkdata.matrix->dim, bulkdata.device_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
        printf("CSR conversion complete\n\n\n");
    }

    double approx_condition_number;
    if (estimate_condition_number) {
        approx_condition_number = condest(cusparseHandle, cublasHandle, &bulkdata);
    }

    //_______________ CUDA _____________________
    double CG_time = 0, JacPCG_time = 0, SSORPCG_time = 0, bicgstab_time = 0, JACOBIbicgstab_time = 0, SSORbicgstab_time = 0;
    int CGiter = 0, JacPCGiter = 0, SSORPCGiter = 0, BICiter = 0, JACOBIBICiter = 0, SSORBICiter = 0;

    if (CG) {
        start = clock();
        CGiter = CG_method(cusparseHandle, cublasHandle, &bulkdata);
        end = clock();
        CG_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("CG Method completed in %f seconds\n", CG_time);
    }
    if (JacPCG) {
        //int tests = 100;
        //double* ctimes = (double*)malloc(sizeof(double) * tests);
        //printf("MADE HERE");
        //for (int i = 0; i < tests; i++) {
            start = clock();
            JacPCGiter = PCG_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
            end = clock();
            JacPCG_time = ((double)(end - start) / CLOCKS_PER_SEC);
            printf("JACOBI PCG Method completed in %f seconds\n", JacPCG_time);
            //ctimes[i] = JacPCG_time;

        //}

        //char filename[] = "cudatimes_pbic.txt";
        //FILE* file = fopen(filename, "w");
        //if (file == NULL) {
        //    perror("Error opening file");
        //    return;
        //}
        //// Write the values to the file
        //for (size_t i = 0; i < tests; ++i) {
        //    fprintf(file, "%.15f\n", ctimes[i]);
        //}
        //// Close the file
        //fclose(file);
        //printf("\nConvergence values saved to %s\n", filename);
    }

    if (SSORPCG) {
        start = clock();
        SSORPCGiter = PCG_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
        end = clock();
        SSORPCG_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("SSOR PCG Method completed in %f seconds\n", SSORPCG_time);
    }
    if (BIC) {
        start = clock();
        BICiter = BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata);
        end = clock();
        bicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("BiCGSTAB Method completed in %f seconds\n", bicgstab_time);
    }
    if (JacobiBIC) {
        start = clock();
        JACOBIBICiter = Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
        end = clock();
        JACOBIbicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("Jacobi Preconditioned BiCGSTAB Method completed in %f seconds\n", JACOBIbicgstab_time);

    }
    if (SSORBIC) {
        start = clock();
        SSORBICiter = Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
        end = clock();
        SSORbicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("SSOR Preconditioned BiCGSTAB Method completed in %f seconds\n", SSORbicgstab_time);
    }

    printf("\n");
    if (CG) { printf("CG: %f seconds   %d iterations\n", CG_time, CGiter); }
    if (JacPCG) { printf("Jacobi PCG: %f seconds   %d iterations\n", JacPCG_time, JacPCGiter); }
    if (SSORPCG) { printf("SSOR PCG: %f seconds   %d iterations\n", SSORPCG_time, SSORPCGiter); }
    if (BIC) { printf("BiCGSTAB: %f seconds   %d iterations\n", bicgstab_time, BICiter); }
    if (JacobiBIC) { printf("Jacobi BiCGSTAB: %f seconds   %d iterations\n", JACOBIbicgstab_time, JACOBIBICiter); }
    if (SSORBIC) { printf("SSOR BiCGSTAB: %f seconds   %d iterations\n", SSORbicgstab_time, SSORBICiter); }

    csr_matrix tomMat;
    tomMat.n1 = bulkdata.matrix->dim;
    tomMat.n2 = bulkdata.matrix->dim;
    tomMat.nnz = bulkdata.matrix->nonzeros;
    tomMat.col_index = (int*)malloc(bulkdata.matrix->nonzeros * sizeof(int));
    tomMat.row_ptr = (int*)malloc((bulkdata.matrix->dim + 1) * sizeof(int));
    tomMat.value = (double*)malloc(bulkdata.matrix->nonzeros * sizeof(double));

    cudaMemcpy(tomMat.row_ptr, bulkdata.device_csrRowOffsets, (bulkdata.matrix->dim + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(tomMat.col_index, bulkdata.d_mat_col, (bulkdata.matrix->nonzeros) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(tomMat.value, bulkdata.d_mat_value, (bulkdata.matrix->nonzeros) * sizeof(double), cudaMemcpyDeviceToHost);
    /*memcpy(tomMat.col_index, bulkdata.matrix->col, bulkdata.matrix->nonzeros * sizeof(int));
    memcpy(tomMat.value, bulkdata.matrix->value, bulkdata.matrix->nonzeros * sizeof(double));*/


    //double* resultVec = (double*)malloc(bulkdata.matrix->dim);
    double* resultVec = (double*)calloc(bulkdata.matrix->dim, sizeof(double));

    int jacIter;
    jacIter = JacobiPCG_GPU(cusparseHandle, cublasHandle, &tomMat, bulkdata.vector->value, resultVec);

    //_______________ cuSOLVER _____________________

    //start = clock();
    //cuSOLVER_cholesky(cusolverHandle, &bulkdata);
    //end = clock();
    //CG_time = ((double)(end - start) / CLOCKS_PER_SEC);
    //printf("cuSOLVER Cholesky completed in %f seconds\n", CG_time);

    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < 20; i++) {
    //    printf("%f\n", bulkdata.host_result_vector[i]);
    //}

    // destroy handles and free memory
    destroy_handles(cusparseHandle, cublasHandle, cusolverHandle);
    freeFEAdataStruct(&bulkdata);

    cudaMemGetInfo(&freeMemEnd, &totalMem);
    double double_freeMemStart = freeMemStart / (1024.0 * 1024.0);
    double double_freeMemEnd = freeMemEnd / (1024.0 * 1024.0);
    printf("\n\n%.2f MB of GPU memory not freed\n", (double_freeMemStart - double_freeMemEnd));

    printf("\n------program success------\n");
    return 0;
}