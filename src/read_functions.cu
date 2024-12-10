#include <read_functions.h>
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

    bulkdata->vector->value = (real*)malloc(numrows * sizeof(real));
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
            // Use strtod for fast conversion of real values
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
    real value;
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
    printf("\nDegrees of freedom: %d, Non-zeros: %d\n", matrix->dim, nonzeros);

    // Allocate memory for the matrix data
    matrix->row = (int*)malloc(nonzeros * sizeof(int));
    matrix->col = (int*)malloc(nonzeros * sizeof(int));
    matrix->value = (real*)malloc(nonzeros * sizeof(real));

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
    MatrixEntry *m = bulkdata->matrix;
    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    int32 identifyer[] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    if (m->nonzeros < 0) return -1;
    int32 actual_written_bytes = fwrite(identifyer, sizeof(identifyer), 1, fp);

    actual_written_bytes = fwrite(&(m->dim), sizeof(int32), 1, fp);
    actual_written_bytes = fwrite(&(m->dim), sizeof(int32), 1, fp);
    actual_written_bytes = fwrite(&(m->nonzeros), sizeof(int32), 1, fp);
    actual_written_bytes = fwrite(m->row, sizeof(int32) * m->nonzeros, 1, fp);
    actual_written_bytes = fwrite(m->col, sizeof(int32) * m->nonzeros, 1, fp);
    actual_written_bytes = fwrite(m->value, sizeof(real64) * m->nonzeros, 1, fp);
    int32 file_size = ftell(fp);
    if (file_size != ((sizeof(int32) * 2 + sizeof(real64)) * m->nonzeros + 40 + 12)) return -1;
    fclose(fp);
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
    printf("\n---------- beginning matrix read ----------\n");

    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        printf("Unable to open file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    if (!is_binary_content(fp)) {
        printf("ASCII file detected, incorrect read type selected\n");
        exit(EXIT_FAILURE);
    }

    MatrixEntry* m = bulkdata->matrix;

    int32 identifyer[10];
    int32 actual_read_bytes = fread(identifyer, sizeof(int32) * 10, 1, fp);
    /* Check that we got the entire identifyer. */
    if (!actual_read_bytes) return -1;

    int32 matrix_meta_data[3];
    actual_read_bytes = fread(matrix_meta_data, sizeof(int32) * 3, 1, fp);
    /* Check that we got the entire identifyer. */
    if (!actual_read_bytes) return -2;

    /* Sanity check the matrix size and nnz. */
    int32 header_row_count = matrix_meta_data[0];
    int32 header_col_count = matrix_meta_data[1];
    int32 header_non_zero_count = matrix_meta_data[2];

    if (header_row_count < 0) return -3;
    if (header_col_count < 0) return -4;
    if (header_non_zero_count < 0) return -5;

    /* Read bulk to ram and verify reads. */
    int32* bulk_row = (int32*)calloc(header_non_zero_count, sizeof(int32));
    if (!bulk_row) { return -6; }
    size_t size = header_non_zero_count * sizeof(int32);
    actual_read_bytes = fread(bulk_row, header_non_zero_count * sizeof(int32), 1, fp);
    if (!actual_read_bytes) return -7;

    int32* bulk_col = (int32*)calloc(header_non_zero_count, sizeof(int32));
    if (!bulk_col) { free(bulk_row); return -8; }
    actual_read_bytes = fread(bulk_col, header_non_zero_count * sizeof(int32), 1, fp);
    if (!actual_read_bytes) return -9;


#ifdef SINGLE_PRECISION
    /* Read values as doubles (real64) */
    real64* temp_bulk_value = (real64*)calloc(header_non_zero_count, sizeof(real64));
    if (!temp_bulk_value) { free(bulk_row); free(bulk_col); return -10; }
    actual_read_bytes = fread(temp_bulk_value, header_non_zero_count * sizeof(real64), 1, fp);
    if (!actual_read_bytes) { free(bulk_row); free(bulk_col); free(temp_bulk_value); return -11; }

    /* Allocate for float values (real) and convert */
    real* bulk_value = (real*)calloc(header_non_zero_count, sizeof(real));
    if (!bulk_value) { free(bulk_row); free(bulk_col); free(temp_bulk_value); return -12; }
    for (int32 i = 0; i < header_non_zero_count; i++) {
        bulk_value[i] = (real)temp_bulk_value[i]; // Convert double to float
    }
    free(temp_bulk_value); // Free the temporary double array
#else
    real64* bulk_value = (real64*)calloc(header_non_zero_count, sizeof(real64));
    if (!bulk_value) { free(bulk_row); free(bulk_col); return -10; }
    actual_read_bytes = fread(bulk_value, header_non_zero_count * sizeof(real64), 1, fp);
    if (!actual_read_bytes) return -11;
#endif

    /* Sanity check rows and cols. */
    for (int32 i = 0; i < header_non_zero_count; i++) {
        if (bulk_row[i] < 0 || bulk_col[i] < 0) {
            free(bulk_row);
            free(bulk_col);
            free(bulk_value);
            return -12;
        }
    }

    /* All looks good. */
    m->row = bulk_row;
    m->col = bulk_col;
    m->value = bulk_value;

    m->dim = header_row_count;
    m->nonzeros = header_non_zero_count;
    fclose(fp);
    printf("\n---------- matrix read complete ----------\n");
    return 0;
}
