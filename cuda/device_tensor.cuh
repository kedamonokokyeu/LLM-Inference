/*
DeviceTensor object that automatically allocates and frees GPU memory, while keeping track of the 
tensor's shape, size, and memory address. 

No need to write cudaMalloc to allocate memory, create pointers, and constantly run cudaFree() for cleanup.
*/

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../tensor.h"
#include "cuda_check.cuh"

struct DeviceTensor {
    std::vector<std::size_t> shape;
    std::size_t num_elements = 0;
    float* device_data = nullptr; // GPU address

    explicit DeviceTensor(const std::vector<std::size_t>& shape_in) : shape(shape_in) {
        /* 
        Constructor for DeviceTensor, and prevents implicit conversion into a DeviceTensor. 
        
        The destructors and move constructor special functions run AUTOMATICALLY -- these functions are never called.
        */
        num_elements = 1;
        for (std::size_t dim_size : shape) {
            num_elements *= dim_size;
        }
        // allocate num_bytes() bytes of GPU memory, store the allocated m
        // memory address in device_data using &device_data
        CUDA_CHECK(cudaMalloc(&device_data, num_bytes())); 
    }

    ~DeviceTensor() {
        // the tilde (~) sign defines the destructor (automatically runs when an object is destroyed to clean up resources)
        if (device_data != nullptr) {
            // if memory been allocated in GPU, free it
            cudaFree(device_data);
        }
    }

    // prevent double-free errors, where two objects could hold the same GPU memory address
    // when both destructors run, they'd try to free the same allocation
    DeviceTensor(const DeviceTensor&) = delete;     // disable the copy constructor (the DeviceTensor& part takes another DeviceTensor by refrence, and we delete it)
    DeviceTensor& operator=(const DeviceTensor&) = delete; // prohibits copying the object

    // how to transfer GPU memory ownership between DeviceTensor objects without copying actual data
    DeviceTensor(DeviceTensor&& other) noexcept : shape(std::move(other.shape)), num_elements(other.num_elements), device_data(other.device_data) {
        /*
        Construct accepts objects whose resources can be transferred.
        other is the object to take resources from.
        noexcept promises the function won't throw exception.

        shape(std::move(other.shape)): moves the shape vector into the new object
        num_elements(other.num_elements): copies element count
        device_data(other.device_data): copies the GPU memory address, not the GPU data
        */
        other.num_elements = 0;
        other.device_data = nullptr;
    }    
    
    DeviceTensor& operator=(DeviceTensor&& other) noexcept {
        /*
        Defining the operator, or how to assign a movable DeviceTensor to an existing DeviceTensor,
        and return a reference to the destination without throwing exceptions. For example, if I ha
        a tensor, but I want to replace it with the result of another computation. 
        */
        if (this != &other) {
            if (device_data != nullptr) {
                cudaFree(device_data);  // release what we owned before taking over
            }
            shape = std::move(other.shape); // moving shape vector
            num_elements = other.num_elements;
            device_data = other.device_data;
            other.num_elements = 0;
            other.device_data = nullptr;
        }
        return *this;  // this points to the object that owns GPU allocation
    }

    std::size_t num_bytes() const {
        return num_elements * sizeof(float); // number of bytes to store one float
    }
};

// we move instead of copy because copying GPU pointer would make two bojects that try to free the same memory (moving transfers ownership to only one object)

// shortcuts for copying tensor data between CPU RAM and GPU VRAM
inline DeviceTensor upload(const Tensor& host_tensor) {
    DeviceTensor device_tensor(host_tensor.shape);
    CUDA_CHECK(cudaMemcpy(device_tensor.device_data, host_tensor.data.data(),
                          device_tensor.num_bytes(), cudaMemcpyHostToDevice));
    return device_tensor;  // moved out, not copied (returns new GPU tensor)
}

// GPU DeviceTensor -> new CPU Tensor
inline Tensor download(const DeviceTensor& device_tensor) {
    Tensor host_tensor(device_tensor.shape);
    CUDA_CHECK(cudaMemcpy(host_tensor.data.data(), device_tensor.device_data, device_tensor.num_bytes(), cudaMemcpyDeviceToHost));
    return host_tensor; // returns CPU tensor
}
