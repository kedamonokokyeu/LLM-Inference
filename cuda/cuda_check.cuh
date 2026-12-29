/*
Error checking for CUDA calls because CUA reports errors through return codes, not exceptions.
*/

#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// all calls will be wrapped with this to track errors
// a macro definition -- you pass in the function call and it checks whether it successfully ran or not
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t status = (call);                                          \
        if (status != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",                 \
                         cudaGetErrorString(status), __FILE__, __LINE__);     \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0) // code executes once, because 0 is false and prevents syntax problems when using the macro inside if/else statements

