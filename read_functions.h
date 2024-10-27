#ifndef READ_FUNCTIONS_H
#define READ_FUNCTIONS_H

#include "common_includes.h"

VectorEntry* read_coo_vector_and_update_matrix(const char* filename, MatrixEntry* matrix);
MatrixEntry* read_coo_matrix(const char* filename, MatrixEntry* matrix);

//MatrixEntry* read_coo_matrix(const char *filename);
//VectorEntry* read_coo_vector(const char* filename, int numcols);

#endif