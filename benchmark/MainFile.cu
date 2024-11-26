#include <time.h>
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

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallmat3.mtx";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallb3.mtx";

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallmat4.mtx";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallb4.mtx";

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Thermal/Set_1/mat_free_free.coo";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Thermal/Set_1/b_free_free.b";
//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Structural/Set_1/mat_free_free.coo";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Structural/Set_1/b_free_free.b";

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Adjoint_1/Set_1/mat_free_free.coo";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Adjoint_1/Set_1/b_free_free.b";
//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Adjoint_2/Set_1/mat_free_free.coo";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Adjoint_2/Set_1/b_free_free.b";

char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/stiffness_matrix_slitted_beam_86k_dof.txt";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/force_vector_86k_dof.txt";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Binary Test/86k_BinaryFormat.coo";

//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/3600k_dof/force_vector_3600k_dof.txt";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Binary Test/3600k_BinaryFormat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/250k/250kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/250k/250kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/500k/500kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/500k/500kMat.coo";

char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/1000k/1000kVec.b";
char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/1000k/1000kMat.coo";
//
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/2000k/2000kVec.b";
//char binaryFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/24-11-26_Test_Matrices/2000k/2000kMat.coo";

//char binaryFile[] = "3600k_BinaryFormat.coo";
//char vectorFile[] = "force_vector_3600k_dof.txt";


char writeFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Binary Test/86k_BinaryFormat.coo";

int main() {
    /*int CG = 1;
    int JacobiPCG = 1;
    int SSORPCG = 1;
    int BIC = 1;
    int JacobiBIC = 0;
    int SSORBIC = 0;*/

    int CG = 0;
    int JacobiPCG = 0;
    int SSORPCG = 0;
    int BIC = 0;
    int JacobiBIC = 1;
    int SSORBIC = 1;

    int binaryRead = 1;
    int binaryWrite = 0;
    int RCM = 0;
    int RCMsave = 0;


    clock_t start, end; // timer variables
    cusparseHandle_t cusparseHandle;
    cublasHandle_t cublasHandle;
    cusolverSpHandle_t cusolverHandle;
    create_handles(&cusparseHandle, &cublasHandle, &cusolverHandle);

    printDeviceInfo(); // print CUDA device info
    printf("Initial device memory state:");
    printGPUMemoryUsage();

    //cudaProfilerStop();
    FEAData bulkdata; // store all data in a single struct to pass into functions later on
    bulkdata.matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // Allocate matrix struct memory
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
        printf("\n\nDegrees of freedom: %d, Non-zeros: %d\n\n", bulkdata.matrix->dim, bulkdata.matrix->nonzeros);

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
    end = clock();
    printf("Data read completed in %lf seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));

    bulkdata.host_result_vector = (double*)malloc(bulkdata.matrix->dim * sizeof(double)); // allocate memory for result vector
    gpu_memset(&bulkdata); // allocate memory on GPU for standard variables used in all methods

    unsigned long long int dim = (unsigned long long int)bulkdata.matrix->dim;
    unsigned long long int result = dim * dim;
    double sparsity = (1.0 - ((double)bulkdata.matrix->nonzeros / (double)result)) * 100.0;
    printf("\nMatrix sparsity %.5f%%\n", sparsity); // determine sparsity. cuSparse library targets matrices with sparsity 70%-99%.

    //Sort the COO matrix by row and column before converting to CSR, required for RCM sort
    printf("\nSorting matrix and converting to CSR\n");
    sortCOOMatrix(cusparseHandle, bulkdata.matrix->dim, bulkdata.matrix->dim, bulkdata.matrix->nonzeros, bulkdata.d_mat_row, bulkdata.d_mat_col, bulkdata.d_mat_value);
    checkCusparseError(cusparseXcoo2csr(cusparseHandle, bulkdata.d_mat_row, bulkdata.matrix->nonzeros, bulkdata.matrix->dim, bulkdata.device_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
    printf("CSR conversion complete\n\n\n");

    if (RCM != 0) {
        printf("Applying reverse Cuthill-McKee algorithm\n");
        RCM_sort(cusparseHandle, cusolverHandle, &bulkdata, RCMsave);
        printf("Reverse Cuthill-McKee algorithm complete. Converting to CSR.\n");

        // re-sort the newly reordered matrix and create new CSR index array
        sortCOOMatrix(cusparseHandle, bulkdata.matrix->dim, bulkdata.matrix->dim, bulkdata.matrix->nonzeros, bulkdata.d_mat_row, bulkdata.d_mat_col, bulkdata.d_mat_value);
        checkCusparseError(cusparseXcoo2csr(cusparseHandle, bulkdata.d_mat_row, bulkdata.matrix->nonzeros, bulkdata.matrix->dim, bulkdata.device_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
        printf("CSR conversion complete\n\n\n");
    }

    /* for (int i = 0; i < 20; i++) {
         printf("%d %d %lf\n", bulkdata.matrix->row[i], bulkdata.matrix->col[i], bulkdata.matrix->value[i]);
     }
     for (int i = bulkdata.matrix->nonzeros-1; i > bulkdata.matrix->nonzeros-20; i--) {
         printf("%d %d %lf\n", bulkdata.matrix->row[i], bulkdata.matrix->col[i], bulkdata.matrix->value[i]);
     }*/
     //_______________ CUDA _____________________
    double CG_time = 0, JACOBIPCG_time = 0, SSORPCG_time = 0, bicgstab_time = 0, JACOBIbicgstab_time = 0, SSORbicgstab_time = 0;
    int CGiter = 0, JACOBIPCGiter = 0, SSORPCGiter = 0, BICiter = 0, JACOBIBICiter = 0, SSORBICiter = 0;

    if (CG) {
        start = clock();
        CGiter = CG_method(cusparseHandle, cublasHandle, &bulkdata);
        end = clock();
        CG_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("CG Method completed in %lf seconds\n", CG_time);
    }
    if (JacobiPCG) {
        start = clock();
        JACOBIPCGiter = PCG_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
        end = clock();
        JACOBIPCG_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("JACOBI PCG Method completed in %lf seconds\n", JACOBIPCG_time);
    }
    if (SSORPCG) {
        start = clock();
        SSORPCGiter = PCG_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
        end = clock();
        SSORPCG_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("SSOR PCG Method completed in %lf seconds\n", SSORPCG_time);
    }
    if (BIC) {
        start = clock();
        BICiter = BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata);
        end = clock();
        bicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("BiCGSTAB Method completed in %lf seconds\n", bicgstab_time);
    }
    if (JacobiBIC) {
        start = clock();
        JACOBIBICiter = Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
        end = clock();
        JACOBIbicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("Jacobi Preconditioned BiCGSTAB Method completed in %lf seconds\n", JACOBIbicgstab_time);
    }
    if (SSORBIC) {
        start = clock();
        SSORBICiter = Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
        end = clock();
        SSORbicgstab_time = ((double)(end - start) / CLOCKS_PER_SEC);
        printf("SSOR Preconditioned BiCGSTAB Method completed in %lf seconds\n", SSORbicgstab_time);
    }

    printf("\n");
    if (CG) { printf("CG: %lf seconds   %d iterations\n", CG_time, CGiter); }
    if (JacobiPCG) { printf("Jacobi PCG: %lf seconds   %d iterations\n", JACOBIPCG_time, JACOBIPCGiter); }
    if (SSORPCG) { printf("SSOR PCG: %lf seconds   %d iterations\n", SSORPCG_time, SSORPCGiter); }
    if (BIC) { printf("BiCGSTAB: %lf seconds   %d iterations\n", bicgstab_time, BICiter); }
    if (JacobiBIC) { printf("Jacobi BiCGSTAB: %lf seconds   %d iterations\n", JACOBIbicgstab_time, JACOBIBICiter); }
    if (SSORBIC) { printf("SSOR BiCGSTAB: %lf seconds   %d iterations\n", SSORbicgstab_time, SSORBICiter); }


    //_______________ cuSOLVER _____________________

    //start = clock();
    //cuSOLVER_cholesky(cusolverHandle, &bulkdata);
    //end = clock();
    //CG_time = ((double)(end - start) / CLOCKS_PER_SEC);
    //printf("cuSOLVER Cholesky completed in %lf seconds\n", CG_time);

    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < 20; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    // destroy handles and free memory
    destroy_handles(cusparseHandle, cublasHandle, cusolverHandle);
    freeFEAdataStruct(&bulkdata);

    printf("\n------program success------\n");
    //system("pause"); // Waits for any key press before closing
    return 0;
}