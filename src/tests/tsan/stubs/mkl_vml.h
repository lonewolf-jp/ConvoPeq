#pragma once
#include "mkl.h"

void vdAdd(const double* a, const double* b, double* y, MKL_INT n);
void vdMul(const double* a, const double* b, double* y, MKL_INT n);
