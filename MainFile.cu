#include <time.h>
#include "common_includes.h"
#include "host_functions.h"
#include "read_functions.h"
#include "CG_method.h"
#include "PCG_Method.h"
#include "BiCGSTAB_Method.h"
#include "Preconditioned_BiCGSTAB_Method.h"
#include "preconditioners.h" // used for COO sorting before CSR conversion

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallmat4.mtx";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/SmallTestMatrix4TomFormat/smallb4.mtx";
char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/stiffness_matrix_slitted_beam_86k_dof.txt";
char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/force_vector_86k_dof.txt";

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/testset.txt";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/86k_dof/testvec.txt";

//char matrixFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/3600k_dof/stiffness_matrix_partial_beam_3600k_dof.txt";
//char vectorFile[] = "C:/Users/benne/OneDrive/BA 2/Matrix Data/Test_Matrices_incl_constrains/3600k_dof/force_vector_3600k_dof.txt";

void checkpairing(MatrixEntry* matrix, int i) {
    int input_row = matrix->row[i];
    int input_col = matrix->col[i];

    int check_row = matrix->col[i]; // swap i, j for pairing check
    int check_col = matrix->row[i];

    for (int k = 0; k < matrix->nonzeros; k++) {
        if (matrix->row[k] == check_row && matrix->col[k] == check_col) {
            return;
        }
    }
    printf("MIRROR VALUE NOT FOUND %d %d %d %d %.20lf\n", input_row, input_col, check_row, check_col, matrix->value[i]);
}

void test_define(FEAData *bulkdata) {
    MatrixEntry* matrix = bulkdata->matrix;
    bulkdata->vector = (VectorEntry*)malloc(sizeof(VectorEntry));
    VectorEntry* vector = bulkdata->vector;

    int testsize = 20000;
    double sparcity = 0.7;
    int nonzeros = testsize + 2 * (int)(testsize * (1-sparcity));
    // Allocate memory for the matrix data
    matrix->row = (int*)malloc(nonzeros * sizeof(int));
    matrix->col = (int*)malloc(nonzeros * sizeof(int));
    matrix->value = (double*)malloc(nonzeros * sizeof(double));
    vector->value = (double*)malloc(testsize * sizeof(double));

    int totind = 0;
    int totvals = 0;

    for (int i = 0; i < testsize; i++) {
        for (int j = 0; j < testsize; j++) {
            //printf("INDEXES: %d %d\n", i, j);
            if (i == j) {
                matrix->row[totind] = i;
                matrix->col[totind] = i;
                matrix->value[totind] = i + 1;
                totind++;
            }
            else if ( (((double)rand() / RAND_MAX) >= sparcity) && (totvals < (nonzeros-testsize)) && (i!= 0) && (j!=0)) {
                matrix->row[totind] = i;
                matrix->col[totind] = j;
                matrix->value[totind] = ((double)i + (double)j) / 100;
                totvals++;
                totind++;

                matrix->row[totind] = j;
                matrix->col[totind] = i;
                matrix->value[totind] = ((double)i + (double)j) / 100;
                totvals++;
                totind++;
            }
        }
    }

    matrix->dim = testsize;
    matrix->nonzeros = testsize+totvals;

    for (int i = 0; i < testsize; i++) {
        vector->value[i] = i + 1;
    }
    /*for (int i = 0; i < matrix->nonzeros; i++) {
        printf("%lf %d %d\n", matrix->value[i], matrix->row[i], matrix->col[i]);
    }*/
    //printf("%d %d", totvals, nonzeros);
}

int main() {
    clock_t start, end; // timer variables
    cusparseHandle_t cusparseHandle; // Declare a cusparseHandle_t variable
    cublasHandle_t cublasHandle; // Declare a cublasHandle_t variable344
    cusparseCreate(&cusparseHandle); // Fill handle with context information
    cublasCreate(&cublasHandle); // Fill handle with context information

    printDeviceInfo(); // print CUDA device info

    FEAData bulkdata; // store all data in a single struct to pass into functions later on
    bulkdata.matrix = (MatrixEntry*)malloc(sizeof(MatrixEntry)); // Allocate matrix struct memory
    if (bulkdata.matrix == NULL) {
        printf("Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    start = clock();
    bulkdata.vector = read_coo_vector_and_update_matrix(vectorFile, bulkdata.matrix); // fill vector with data and set matrix dim
    read_coo_matrix(matrixFile, bulkdata.matrix); // fill matrix with remaining data
    end = clock();
    printf("Data read completed in %lf seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));

    //test_define(&bulkdata);
    //print_mat_vec(bulkdata.matrix, bulkdata.vector); // print matrix and vector, for error check purposes only

    bulkdata.host_result_vector = (double*)malloc(bulkdata.matrix->dim * sizeof(double)); // allocate memory for result vector
    gpu_memset(&bulkdata); // allocate memory on GPU for standard variables used in all methods
    
    double sparsity = (1 - ((double)bulkdata.matrix->nonzeros/((unsigned long int)bulkdata.matrix->dim * (unsigned long int)bulkdata.matrix->dim))) * 100;
    printf("\nMatrix sparsity %.2f%%\n", sparsity); // determine sparsity. cuSparse library targets matrices with sparsity 70%-99%.

    //Sort the COO matrix by row and column before converting to CSR
    sortCOOMatrix(cusparseHandle, bulkdata.matrix->dim, bulkdata.matrix->dim, bulkdata.matrix->nonzeros, bulkdata.d_mat_row, bulkdata.d_mat_col, bulkdata.d_mat_value);
    checkCusparseError(cusparseXcoo2csr(cusparseHandle, bulkdata.d_mat_row, bulkdata.matrix->nonzeros, bulkdata.matrix->dim, bulkdata.device_csrRowOffsets, CUSPARSE_INDEX_BASE_ZERO), "CSR conversion error"); // convert COO matrix to CSR
    
    int above = 0, diag = 0, below = 0;
    for (int i = 0; i < bulkdata.matrix->nonzeros; i++) {
        if (bulkdata.matrix->row[i] > bulkdata.matrix->col[i]) {
            //checkpairing(bulkdata.matrix, i);
            below++;
        }
        else if (bulkdata.matrix->row[i] == bulkdata.matrix->col[i]) {
            diag++;
        }
        else if (bulkdata.matrix->row[i] < bulkdata.matrix->col[i]) {
            checkpairing(bulkdata.matrix, i); // REINSERT IF CHECKING FOR MISSING VALUES
            above++;
        }
    }
    printf("%d %d %d", above, diag, below);
    exit(EXIT_SUCCESS);
    

    //_______________ Methods Begin _____________________


    //double* temp = (double*)malloc((bulkdata.matrix->nonzeros) * sizeof(double));
    ////int* temp2 = (int*)malloc((bulkdata.matrix->nonzeros) * sizeof(int));
    //cudaMemcpy(temp, bulkdata.d_mat_value, (bulkdata.matrix->nonzeros)*sizeof(double), cudaMemcpyDeviceToHost);
    //for (int i = 0; i < bulkdata.matrix->nonzeros ; i++) {
    //    if (temp[i] == 0) {
    //        printf("FAILURE FOUND");
    //    }
    //}
    //printf("\n%d", bulkdata.matrix->nonzeros);
    //printf("\n%lf\n", temp[bulkdata.matrix->nonzeros - 1]);
    //exit(EXIT_FAILURE);

    //start = clock();
    //CG_method(cusparseHandle, cublasHandle, &bulkdata);
    //end = clock();
    //printf("CG Method completed in %lf seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));
    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < bulkdata.matrix->dim; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    //start = clock();
    //PCG_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
    //end = clock();
    //printf("PCG Method completed in %lf seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));
    /*printf("\fResult vector looks like:\n");
    for (int i = 0; i < bulkdata.matrix->dim; i++) {
        printf("%lf\n", bulkdata.host_result_vector[i]);
    }*/

    start = clock();
    PCG_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
    end = clock();
    printf("PCG Method completed in %lf seconds\n", ((double)(end - start) / CLOCKS_PER_SEC));
    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < bulkdata.matrix->dim; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    //BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata);
    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < bulkdata.matrix->dim; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    //Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, JACOBI);
    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < bulkdata.matrix->dim; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    //Preconditioned_BiCGSTAB_Method(cusparseHandle, cublasHandle, &bulkdata, SSOR);
    //printf("\fResult vector looks like:\n");
    //for (int i = 0; i < bulkdata.matrix->dim; i++) {
    //    printf("%lf\n", bulkdata.host_result_vector[i]);
    //}

    // destroy handles and free memory
    cublasDestroy(cublasHandle);
    cusparseDestroy(cusparseHandle);
    freeFEAdataStruct(&bulkdata);

    printf("\n------program success------\n");
    return 0;
}