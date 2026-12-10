#pragma once
// Test-only DFTI stub for the Linux TSan build.
using DFTI_DESCRIPTOR_HANDLE = void*;

void DftiFreeDescriptor(DFTI_DESCRIPTOR_HANDLE* handle);
