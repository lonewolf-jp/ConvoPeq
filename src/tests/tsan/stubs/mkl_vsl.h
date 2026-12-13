#pragma once
// Test-only VSL stub for the Linux TSan build.
#include "mkl.h"

using VSLStreamStatePtr = void*;

constexpr MKL_INT VSL_BRNG_SFMT19937 = 0;
constexpr MKL_INT VSL_STATUS_OK = 0;
constexpr MKL_INT VSL_RNG_METHOD_UNIFORM_STD = 0;

MKL_INT vslNewStream(VSLStreamStatePtr* stream, MKL_INT brng, unsigned int seed);
MKL_INT vslDeleteStream(VSLStreamStatePtr* stream);
MKL_INT vdRngUniform(MKL_INT method, VSLStreamStatePtr stream, MKL_INT n,
                     double* r, double a, double b);
