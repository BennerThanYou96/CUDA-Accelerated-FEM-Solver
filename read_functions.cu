#include "read_functions.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <ctype.h>
#include <stdlib.h>

//#define BUFFER_SIZE 1024  // 1 KB buffer
#define BUFFER_SIZE 1048576  // 1 MB buffer
//#define BUFFER_SIZE 16777216 // 16 MB buffer

int is_binary_content(FILE* file) {
    unsigned char buffer[512];
    size_t bytes_read = fread(buffer, 1, sizeof(buffer), file);

    for (size_t i = 0; i < bytes_read; i++) {
        if (!isprint(buffer[i]) && !isspace(buffer[i])) {
            fseek(file, 0, SEEK_SET); // Reset file pointer to the beginning
            return 1; // Binary file
        }
    }

    fseek(file, 0, SEEK_SET); // Reset file pointer to the beginning
    return 0; // Text file
}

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
void read_b_vector(const char* filename, FEAData *bulkdata, int binaryRead) {
    int count = 0;
    int numrows;

    printf("\n---------- beginning vector read ----------\n");

    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    if (binaryRead) {
        numrows = bulkdata->matrix->dim;
    }
    else {
        numrows = count_lines(file); // Count the number of rows (lines)
        bulkdata->matrix->dim = numrows; // Update the matrix dimensions
    }

    printf("\nVector rows: %d\n", numrows);

    // Allocate memory for the vector
    bulkdata->vector = (VectorEntry*)malloc(sizeof(VectorEntry));
    if (!bulkdata->vector) {
        printf("Vector struct allocation failed\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    bulkdata->vector->value = (double*)malloc(numrows * sizeof(double));
    if (!bulkdata->vector->value) {
        printf("Vector value allocation failed\n");
        fclose(file);
        exit(EXIT_FAILURE);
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
            bulkdata->vector->value[count] = strtod(line, NULL);
            count++;
            line = strtok(NULL, "\n");
        }
    }

    free(buffer);
    fclose(file);
    printf("\n---------- vector read complete ----------\n\n");
}

void read_coo_matrix(const char* filename, FEAData* bulkdata) {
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
    if (is_binary_content(file)) {
        printf("\nBinary file detected, incorrect read type selected\n");
        exit(EXIT_FAILURE);
    }
    int nonzeros = count_lines(file);  // Count non-zero entries (lines)
    MatrixEntry* matrix = bulkdata->matrix;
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

    // check for symmetry, extra value, and missing values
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
}

int32 coo_to_binary(const char* filename, const FEAData* bulkdata) {
    /*
    * Writes the matrix in binary to a file.
    *
    * FILE:
    * |- int32 row_count -|- int32 col_count -|- int32 non_zero_count -|
    * |- int32 row[0] -|- int32 col[0] -|- real64 value[0] -|
    * |- int32 row[1] -|- int32 col[1] -|- real64 value[1] -|
    * |- int32 row[2] -|- int32 col[2] -|- real64 value[2] -|
    * ...
    * |- int32 row[non_zero_count-1] -|- int32 col[non_zero_count-1] -|- real64 value[non_zero_count-1] -|
    */
    FILE* file = fopen(filename, "wb");
    if (!file) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    printf("ENTERED WRITE FUNCTION\n");
    MatrixEntry* m = bulkdata->matrix;
    const int32* row = m->row;
    const int32* col = m->col;
    const real64* value = m->value;
    const int32 row_count = m->dim;
    const int32 col_count = m->dim;
    const int32 non_zero_count = m->nonzeros;
    printf("made1\n");
    int32 memory_size = non_zero_count * (sizeof(int32) + sizeof(int32) + sizeof(real64)) + sizeof(int) * 3;
    int32 memory_location = 0;
    char* bulk = (char*)calloc(memory_size, 1);
    printf("made2\n");
    /* Check that we got the memory. */
    if (!bulk) {
        return -1;
    }
    printf("made3\n");
    memcpy(&(bulk[memory_location]), &row_count, sizeof(int32)); memory_location += sizeof(int32);
    memcpy(&(bulk[memory_location]), &col_count, sizeof(int32)); memory_location += sizeof(int32);
    memcpy(&(bulk[memory_location]), &non_zero_count, sizeof(int32)); memory_location += sizeof(int32);
    printf("made4\n");
    for (int32 i = 0; i < non_zero_count; i++) {
        memcpy(&(bulk[memory_location]), &(row[i]), sizeof(int32)); memory_location += sizeof(int32);
        memcpy(&(bulk[memory_location]), &(col[i]), sizeof(int32)); memory_location += sizeof(int32);
        memcpy(&(bulk[memory_location]), &(value[i]), sizeof(real64)); memory_location += sizeof(real64);
    }
    printf("made5\n");
    /* Check that we wrote to all bytes, not more or less. */
    if (memory_location != memory_size) {
        free(bulk);
        return -2;
    }
    printf("made6\n");
    fwrite(bulk, memory_size, 1, file);
    printf("Binary file written to %s\n", filename);
    return 0;
}

int32 coo_from_binary(const char* filename, FEAData* bulkdata) {
    /*
    * Reads the matrix from the binary file.
    *
    * FILE:
    * |- int32 row_count -|- int32 col_count -|- int32 non_zero_count -|
    * |- int32 row[0] -|- int32 col[0] -|- real64 value[0] -|
    * |- int32 row[1] -|- int32 col[1] -|- real64 value[1] -|
    * |- int32 row[2] -|- int32 col[2] -|- real64 value[2] -|
    * ...
    * |- int32 row[non_zero_count-1] -|- int32 col[non_zero_count-1] -|- real64 value[non_zero_count-1] -|
    */
    
    FILE* file = fopen(filename, "rb");
    if (!file) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    if (!is_binary_content(file)) {
        printf("ASCII file detected, incorrect read type selected\n");
        exit(EXIT_FAILURE);
    }

    MatrixEntry* m = bulkdata->matrix;
    /* Get the header first. */
    char header[sizeof(int32) * 3];
    int32 actual_read_bytes = fread(header, 1, sizeof(int32) * 3, file);

    /* Check that we got the entire header. */
    if (actual_read_bytes != (sizeof(int32) * 3)) return -1;

    int32 header_row_count;
    int32 header_col_count;
    int32 header_non_zero_count;

    memcpy(&header_row_count, header, sizeof(int32));
    memcpy(&header_col_count, &(header[sizeof(int32)]), sizeof(int32));
    memcpy(&header_non_zero_count, &(header[sizeof(int32) * 2]), sizeof(int32));

    /* Sanity check header. */
    if (header_row_count < 0) return -2;
    if (header_col_count < 0) return -3;
    if (header_non_zero_count < 0) return -4;

    char* bulk = (char*)calloc(header_non_zero_count, sizeof(int32) * 2 + sizeof(real64));
    int32* bulk_row = (int32*)calloc(header_non_zero_count, sizeof(int32));
    int32* bulk_col = (int32*)calloc(header_non_zero_count, sizeof(int32));
    real64* bulk_value = (real64*)calloc(header_non_zero_count, sizeof(real64));

    /* Check that we got the memory. */
    if (!bulk) return -5;
    if (!bulk_row) { free(bulk); return -6; }
    if (!bulk_col) { free(bulk); free(bulk_row); return -7; }
    if (!bulk_value) { free(bulk); free(bulk_row); free(bulk_col); return -8; }

    actual_read_bytes = fread(bulk, 1, header_non_zero_count * (sizeof(int32) * 2 + sizeof(real64)), file);

    /* Check that we got the entire bulk. */
    if (actual_read_bytes != header_non_zero_count * (sizeof(int32) * 2 + sizeof(real64))) return -9;

    int32 memory_location = 0;
    for (int32 i = 0; i < header_non_zero_count; i++) {
        memcpy(&(bulk_row[i]), &(bulk[memory_location]), sizeof(int32)); memory_location += sizeof(int32);
        memcpy(&(bulk_col[i]), &(bulk[memory_location]), sizeof(int32)); memory_location += sizeof(int32);
        memcpy(&(bulk_value[i]), &(bulk[memory_location]), sizeof(real64)); memory_location += sizeof(real64);
    }

    /* Check that we parsed all bytes. */
    if (memory_location != actual_read_bytes) {
        free(bulk);
        free(bulk_row);
        free(bulk_col);
        free(bulk_value);
        return -10;
    }

    /* Sanity check rows and cols. */
    for (int32 i = 0; i < header_non_zero_count; i++) {
        if (bulk_row[i] < 0 || bulk_col[i] < 0) {
            free(bulk);
            free(bulk_row);
            free(bulk_col);
            free(bulk_value);
            return -11;
        }
    }

    /* All looks good. */
    m->row = bulk_row;
    m->col = bulk_col;
    m->value = bulk_value;

    m->dim = header_row_count;
    m->nonzeros = header_non_zero_count;

    return 0;
}
