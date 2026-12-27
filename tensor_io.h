/*
Reading tensors from the binary files written by the Python scripts in reference/.
Python converted tensors into bytes and wrote to files in reference folder, so this
part is meant for C++ (reading the bytes and reconstructing tensors).
*/

#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <unordered_map>

#include "tensor.h"

inline std::uint32_t read_uint32(std::ifstream& file) { // ifstream& = input file stream used to read files
    std::uint32_t value = 0;
    // memory address of value, treating that address as a pointer to raw bytes, finds the number of bytes occupied by value
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!file) {
        throw std::runtime_error("file ended while reading a uint32");
    }
    return value;
}

inline Tensor read_tensor(std::ifstream& file) {
    std::uint32_t num_dims = read_uint32(file);
    std::vector<std::size_t> shape(num_dims);
    for (std::size_t dim = 0; dim < num_dims; ++dim) {
        shape[dim] = read_uint32(file);
    }

    Tensor tensor(shape);
    file.read(reinterpret_cast<char*>(tensor.data.data()), tensor.data.size() * sizeof(float));
    if (!file) {
        throw std::runtime_error("file ended while reading tensor values");
    }
    return tensor;
}

inline std::string read_string(std::ifstream& file) {
    std::uint32_t length = read_uint32(file);
    std::string text(length, '\0');
    file.read(text.data(), length);
    if (!file) {
        throw std::runtime_error("file ended while reading a string");
    }
    return text;
}

inline std::unordered_map<std::string, Tensor> load_weights(const std::string& path) {
    // mapping each weight's name to its tensor of numbers 
    // e.g., "transformer.wte.weight" --> a 50257 * 768 Tensor (token embeddings)
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open weights file: " + path);
    }
    std::unordered_map<std::string, Tensor> weights;
    std::uint32_t num_tensors = read_uint32(file);
    for (std::uint32_t i = 0; i < num_tensors; ++i) {
        std::string name = read_string(file);
        weights.emplace(name, read_tensor(file));  // putting entry
    }
    return weights;
}