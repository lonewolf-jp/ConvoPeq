#pragma once
// Test-only IPP stub for the Linux TSan build. The test target does not compile
// IPP implementation units; this provides only the types/constants used by headers.
#include <cstdint>

using Ipp8u = unsigned char;
using Ipp16u = unsigned short;
using Ipp32u = unsigned int;
using Ipp64u = unsigned long long;
using Ipp8s = signed char;
using Ipp16s = short;
using Ipp32s = int;
using Ipp64s = long long;
using Ipp32f = float;
using Ipp64f = double;
using IppStatus = int;

constexpr IppStatus ippStsNoErr = 0;
constexpr IppStatus ippStsNullPtrErr = -1;
constexpr IppStatus ippStsSizeErr = -2;
constexpr IppStatus ippStsBadArgErr = -3;
constexpr IppStatus ippStsMemAllocErr = -4;

struct IppsFFTSpec_R_64f;
