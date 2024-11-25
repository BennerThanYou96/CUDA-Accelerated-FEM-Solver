#include <host_functions.h>

int calcCUDAcores(cudaDeviceProp devProp) // calculates number of CUDA cores based on architecture
{
    int cores = 0;
    int mp = devProp.multiProcessorCount;
    switch (devProp.major)
    {
    case 2: // Fermi
        if (devProp.minor == 1) cores = mp * 48;
        else cores = mp * 32;
        break;
    case 3: // Kepler
        cores = mp * 192;
        break;
    case 5: // Maxwell
        cores = mp * 128;
        break;
    case 6: // Pascal
        if ((devProp.minor == 1) || (devProp.minor == 2)) cores = mp * 128;
        else if (devProp.minor == 0) cores = mp * 64;
        break;
    case 7: // Volta, Turing
        if ((devProp.minor == 0) || (devProp.minor == 5)) cores = mp * 64;
        else cores = mp * 128;
        break;
    case 8: // Ampere
        if (devProp.minor == 0) cores = mp * 64;
        else if (devProp.minor == 6) cores = mp * 128;
        break;
    default:
        printf("Unknown Architecture!\n");
        break;
    }
    return cores;
}

void printDeviceInfo(void) {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount); // get number of CUDA devices
    for (int device = 0; device < deviceCount; ++device)
    {
        cudaDeviceProp devProp; // declare device property variable (CUDA library object)
        cudaGetDeviceProperties(&devProp, device); // get device properties
        int cores = calcCUDAcores(devProp); // call function to calculate number of CUDA cores based on architecture
        printf("Device %d: %s\n", device, devProp.name);
        printf("CUDA Cores: %d\n", cores);
        printf("Streaming Multiprocessors (SM's): %d\n\n", devProp.multiProcessorCount);
    }
}

void freeFEAdataStruct(FEAData* bulkdata) {
    cudaFree(bulkdata->d_mat_row);
    cudaFree(bulkdata->d_mat_col);
    cudaFree(bulkdata->d_mat_value);
    cudaFree(bulkdata->d_bvector);
    cudaFree(bulkdata->device_result_vector);
    cudaFree(bulkdata->d_xvec);
    cudaFree(bulkdata->device_csrRowOffsets);

    free(bulkdata->matrix->row);
    free(bulkdata->matrix->col);
    free(bulkdata->matrix->value);
    free(bulkdata->matrix); // Free the matrix struct itself

    free(bulkdata->vector->value);
    free(bulkdata->vector); // Free the vector struct itself

    free(bulkdata->host_result_vector); // Free the CPU result vector
}

void print_mat_vec(MatrixEntry* matrix, VectorEntry* vector) { // print matrix and vector for inspection, this function requires that the matrix data be ordered
    printf("\nmatrix looks like:\n");
    int nonzero_index = 0;
    for (int i = 0; i < matrix->dim; i++) {
        for (int j = 0; j < matrix->dim; j++) {
            //printf("%d %d nonzero_index %d row %d col %d value %lf\n", i, j, nonzero_index, matrix->row[nonzero_index], matrix->col[nonzero_index], matrix->value[nonzero_index]);
            if (nonzero_index < matrix->nonzeros && matrix->row[nonzero_index] == i && matrix->col[nonzero_index] == j) {
                printf("%.2f ", matrix->value[nonzero_index]);  // Print the non-zero value
                nonzero_index++;
            } else {
                printf("0.00 ");  // Print implicit zero
            }
        }
        printf("\n");
    }

    printf("\nvector looks like\n");
    for (int i = 0; i < matrix->dim; i++) {
        printf("%lf\n", vector->value[i]);
    }
    printf("\n");
}

void create_handles(cusparseHandle_t *cusparseHandle, cublasHandle_t *cublasHandle, cusolverSpHandle_t *cusolverHandle) {
    cublasCreate(cublasHandle); 
    cusparseCreate(cusparseHandle);
    cusolverSpCreate(cusolverHandle);
}

void destroy_handles(cusparseHandle_t cusparseHandle, cublasHandle_t cublasHandle, cusolverSpHandle_t cusolverHandle) {
    cublasDestroy(cublasHandle);
    cusparseDestroy(cusparseHandle);
    cusolverSpDestroy(cusolverHandle);
}