#ifndef READ_FUNCTIONS_H
#define READ_FUNCTIONS_H

#include "common_includes.h"

void read_b_vector(const char* filename, FEAData *bulkdata, int binaryRead);
void read_coo_matrix(const char* filename, FEAData* bulkdata);

int32 coo_from_binary(const char* filename, FEAData* bulkdata);
int32 coo_to_binary(const char* filename, const FEAData* bulkdata);

#endif