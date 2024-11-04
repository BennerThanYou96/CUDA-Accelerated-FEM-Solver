#include "read_functions.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

//#define BUFFER_SIZE 1024  // 1 KB buffer
#define BUFFER_SIZE 1048576  // 1 MB buffer
//#define BUFFER_SIZE 16777216 // 16 MB buffer

int count_lines(FILE* file) {
    int lines = 0;
    char* buffer = (char*)malloc(BUFFER_SIZE);
    if (!buffer) {
        perror("Failed to allocate memory");
        exit(EXIT_FAILURE);
    }

    size_t bytes_read;
    char* ptr;
    int last_char_was_newline = 1;  // Track if the last character was a newline

    while ((bytes_read = fread(buffer, 1, BUFFER_SIZE, file)) > 0) {
        for (ptr = buffer; ptr < buffer + bytes_read; ++ptr) {
            if (*ptr == '\n') {
                lines++;
                last_char_was_newline = 1;  // Track that we ended on a newline
            }
            else {
                last_char_was_newline = 0;  // Reset if not a newline
            }
        }
    }

    // If the last character wasn't a newline, we had a partial line
    if (!last_char_was_newline) {
        lines++;
    }

    free(buffer);
    rewind(file);  // Go back to the beginning of the file for further reading
    return lines;
}

// Function to read vector and directly modify matrix dimensions (optimized parsing)
VectorEntry* read_coo_vector_and_update_matrix(const char* filename, MatrixEntry* matrix) {
    int count = 0;
    char* end_ptr;

    printf("\n---------- beginning vector read ----------\n");

    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }

    int numrows = count_lines(file); // Count the number of rows (lines)
    matrix->dim = numrows; // Update the matrix dimensions
    printf("\nVector rows: %d\n", numrows);

    // Allocate memory for the vector
    VectorEntry* vector = (VectorEntry*)malloc(sizeof(VectorEntry));
    if (!vector) {
        printf("Vector struct allocation failed\n");
        fclose(file);
        return NULL;
    }

    vector->value = (double*)malloc(numrows * sizeof(double));
    if (!vector->value) {
        printf("Vector value allocation failed\n");
        fclose(file);
        return NULL;
    }

    char* buffer = (char*)malloc(BUFFER_SIZE);
    if (!buffer) {
        perror("Failed to allocate buffer");
        exit(EXIT_FAILURE);
    }

    size_t bytes_read;
    while ((bytes_read = fread(buffer, 1, BUFFER_SIZE, file)) > 0 && count < numrows) {
        char* line = strtok(buffer, "\n");
        while (line != NULL && count < numrows) {
            // Use strtod for fast conversion of double values
            vector->value[count] = strtod(line, &end_ptr);
            count++;
            line = strtok(NULL, "\n");
        }
    }

    free(buffer);
    fclose(file);

    printf("\n---------- vector read complete ----------\n\n");
    return vector;
}

MatrixEntry* read_coo_matrix(const char* filename, MatrixEntry* matrix) {
    int row, col;
    int count = 0;
    double value;
    char* end_ptr;

    printf("\n---------- beginning matrix read ----------\n");

    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }

    int nonzeros = count_lines(file);  // Count non-zero entries (lines)
    matrix->nonzeros = nonzeros;
    printf("\nSquare Dimension: %d, Non-zeros: %d\n", matrix->dim, nonzeros);

    // Allocate memory for the matrix data
    matrix->row = (int*)malloc(nonzeros * sizeof(int));
    matrix->col = (int*)malloc(nonzeros * sizeof(int));
    matrix->value = (double*)malloc(nonzeros * sizeof(double));

    char* buffer = (char*)malloc(BUFFER_SIZE + 1);  // +1 for null terminator
    if (!buffer) {
        perror("Failed to allocate buffer");
        exit(EXIT_FAILURE);
    }

    int strict_lower_mat_count = 0;
    int strict_upper_mat_count = 0;
    int diag_mat_count = 0;

    size_t bytes_read;
    while ((bytes_read = fread(buffer, 1, BUFFER_SIZE, file)) > 0 && count < nonzeros) {
        buffer[bytes_read] = '\0';  // Null-terminate the buffer

        // Check if the last character is not a newline, indicating a potential partial line or end of file
        if (buffer[bytes_read - 1] != '\n' && !feof(file)) {
            // Find the beginning of the partial line by searching backward
            char* last_newline = strrchr(buffer, '\n');
            if (last_newline != NULL) {
                // Calculate how many bytes to rewind by
                int partial_line_length = (buffer + bytes_read) - (last_newline + 1);
                fseek(file, -partial_line_length, SEEK_CUR);  // Rewind to the beginning of the partial line
                *last_newline = '\0';  // Terminate the buffer at the last complete line
            }
            else {
                // No newline found, rewind the entire buffer
                fseek(file, -bytes_read, SEEK_CUR);
                buffer[0] = '\0';  // Clear buffer if no newline was found
            }
        }

        // Tokenize and parse each line in the buffer
        char* line = strtok(buffer, "\n");
        while (line != NULL && count < nonzeros) {
            // Parse row, col, value
            row = (int)strtol(line, &end_ptr, 10);
            col = (int)strtol(end_ptr, &end_ptr, 10);
            value = strtod(end_ptr, NULL);

            if (row > col) {
                strict_lower_mat_count++;
            }
            else if (row < col) {
                strict_upper_mat_count++;
            }
            else if (row == col) {
                diag_mat_count++;
            }

            matrix->row[count] = row - 1;  // change to base 0
            matrix->col[count] = col - 1;  // change to base 0
            matrix->value[count] = value;
            count++;

            line = strtok(NULL, "\n");
            
            if (count % 1000000 == 0) { // give user feedback as to reading progress for
                printf("Nonzeros read: %d of %d\n", count, nonzeros);
            }
        }

        // Check if end of file is reached after reading the buffer
        if (feof(file)) {
            break;  // Exit loop if end of file is reached, even without a newline
        }
    }

    free(buffer);
    fclose(file);

    matrix->strict_lower_nnz = strict_lower_mat_count; // pass number of lower matrix nonzeros into struct to account for non-symmetry through numerical errors

    // check for symmetry and missing values
    if (count != nonzeros) {
        printf("\nError: The number of non-zero elements parsed (%d) does not match the expected count (%d)\n", count, nonzeros);
        exit(EXIT_FAILURE);
    }
    if (strict_lower_mat_count != strict_upper_mat_count) {
        printf("\n*** WARNING *** Matrix is not symmetrical!\nThe number of non-zero elements found in the lower triangular matrix (%d)\ndoes not match the number of non-zero elements found in the upper triangular matrix (%d)\n", strict_lower_mat_count, strict_upper_mat_count);
        //exit(EXIT_FAILURE);
    }
    if (diag_mat_count != matrix->dim) {
        printf("\nError: The number of non-zero elements on the diagonal (%d) does not match the expected count (%d)\n", diag_mat_count, matrix->dim);
        exit(EXIT_FAILURE);
    }

    printf("\nNonzeros read: %d of %d\n", count, nonzeros);
    printf("\n---------- matrix read complete ----------\n");
    return matrix;
}


//-----------------------------------------------------------------------------------------------------------------------------------------------------
// THIS CODE WORKS DO NOT DELETE
//-----------------------------------------------------------------------------------------------------------------------------------------------------

//#include "read_functions.h"
//#include <string.h>
//
//#define MAX_LINE_LENGTH 256
//
//// Helper function to count lines in a file
//int count_lines(FILE* file) {
//    int lines = 0;
//    char buffer[MAX_LINE_LENGTH];
//    while (fgets(buffer, sizeof(buffer), file)) {
//        if (buffer[0] != '%') { // Skip comment lines
//            lines++;
//        }
//    }
//    rewind(file); // Go back to the beginning of the file for further reading
//    return lines;
//}
//
//// Function to read vector and directly modify matrix dimensions
//VectorEntry* read_coo_vector_and_update_matrix(const char* filename, MatrixEntry* matrix) {
//    char buffer[MAX_LINE_LENGTH];
//    int count = 0;
//    double value;
//
//    printf("\n---------- beginning vector read ----------\n");
//
//    FILE* file = fopen(filename, "r");
//    if (!file) {
//        printf("Unable to open file %s\n", filename);
//        exit(EXIT_FAILURE);
//    }
//
//    int numrows = count_lines(file); // Count the number of lines in the vector file (dense vector)
//    matrix->dim = numrows; // Update the matrix dimensions based on the vector dimensions (since it's square)
//    printf("\nVector rows: %d\n", numrows);
//
//    // Allocate memory for the vector
//    VectorEntry* vector = (VectorEntry*)malloc(sizeof(VectorEntry));
//    if (vector == NULL) {
//        printf("Vector struct allocation failed\n");
//        fclose(file);
//        return NULL;
//    }
//
//    vector->value = (double*)malloc(numrows * sizeof(double));
//    if (vector->value == NULL) {
//        printf("Vector value allocation failed\n");
//        fclose(file);
//        return NULL;
//    }
//
//    // Read the vector data
//    while (count < numrows && fgets(buffer, sizeof(buffer), file)) {
//        if (sscanf(buffer, "%lf", &value) == 1) {
//            vector->value[count] = value;
//            count++;
//        }
//    }
//
//    fclose(file);
//    /*for (int j = 0; j < numrows; j++) {
//        j
//    }*/
//    printf("%lf", vector->value[numrows-1]);
//    printf("\n---------- vector read complete ----------\n\n");
//    return vector;
//}
//
//// Function to read matrix, now requires numrows as input and counts nonzeros
//MatrixEntry* read_coo_matrix(const char* filename, MatrixEntry* matrix) {
//    char buffer[MAX_LINE_LENGTH];
//    int row, col;
//    int count = 0;
//    double value;
//    int nonzeros = 0;
//
//    printf("\n---------- beginning matrix read ----------\n");
//
//    FILE* file = fopen(filename, "r");
//    if (!file) {
//        printf("Unable to open file %s\n", filename);
//        exit(EXIT_FAILURE);
//    }
//
//    nonzeros = count_lines(file); // Count non-zero entries (lines)
//    matrix->nonzeros = nonzeros;
//
//    printf("\nSquare Dimension: %d, Non-zeros: %d\n", matrix->dim, nonzeros);
//
//    matrix->row = (int*)malloc(nonzeros * sizeof(int));
//    matrix->col = (int*)malloc(nonzeros * sizeof(int));
//    matrix->value = (double*)malloc(nonzeros * sizeof(double));
//
//    // Read the matrix data
//    while (count < nonzeros && fgets(buffer, sizeof(buffer), file)) {
//        if (sscanf(buffer, "%d %d %lf", &row, &col, &value) == 3) {
//            matrix->row[count] = row - 1; // change to base 0
//            matrix->col[count] = col - 1; // change to base 0
//            matrix->value[count] = value;
//            count++;
//        }
//    }
//
//    fclose(file);
//
//    printf("%lf", matrix->value[nonzeros - 1]);
//    printf("\n---------- matrix read complete ----------\n");
//}