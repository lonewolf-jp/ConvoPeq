#pragma once
// Test-only MKL stub for the Linux TSan build. The test target does not compile
// MKL implementation units; this provides only the declarations used by headers.
#include <cstddef>

using MKL_LONG = long long;
using MKL_INT = int;

void* mkl_malloc(std::size_t size, int alignment);
void mkl_free(void* ptr);
