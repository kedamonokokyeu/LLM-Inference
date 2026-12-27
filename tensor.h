/*
Struct for tensors.
*/

#pragma once  // include header file only once per compilation

#include <iostream>
#include <stdexcept>
#include <cstddef>   // provides std::size_t, an unsigned integer type used for sizes
#include <vector>    // proides std::vector, a dynamically sized array

struct Tensor {
    /* 
    Custom data type called Tensor, containing:
        shape: A vector of integers representing tensor's dimensions
        data: A vector of floating-point numbers storing the tensor's values
    */
    std::vector<std::size_t> shape;
    std::vector<std::size_t> strides;
    std::vector<float> data;

    explicit Tensor(const std::vector<std::size_t>& shape_in) : shape(shape_in), strides(shape_in.size()) {
        /*
        Constructor to create tensors e.g., {2, 3, 4} is two matrices, 
        each containing 3 rows and 4 columns -- combined form one tensor.
        Strides for generalizing how to calculate positions for tensors with 
        different number of dimensions.

        e.g., strides = {3, 1}: moving down one row means skipping 3 elements in data, moving right one column
        means moving 1 element in data.
        */ 
        
        std::size_t running_stride = 1;
        for (std::size_t dim = shape.size(); dim > 0; --dim) {
            strides[dim - 1] = running_stride;
            running_stride *= shape[dim - 1];
        }
        data.resize(running_stride, 0.0f);
    }

    std::size_t flat_index(std::size_t row, std::size_t col) const {
        if (shape.size() != 2) {
            throw std::invalid_argument("at(row, col) needs a 2D tensor");
        }
        if (row >= shape[0] || col >= shape[1]) {
            throw std::out_of_range("at(row, col) index out of range");
        }
        return row * strides[0] + col * strides[1];
    }

    float& at(std::size_t row, std::size_t col) {
        // Normal tensor gets float& version of the at() function (you can write).
        return data[flat_index(row, col)];
    }

    float at(std::size_t row, std::size_t col) const {
        // const tensors should remain static, so at() for these tensors.
        return data[flat_index(row, col)];
    }

    void print() const {
        if (shape.size() != 2) {
            throw std::invalid_argument("print() needs a 2D tensor");
        }
        for (std::size_t row = 0; row < shape[0]; ++row) {
            for (std::size_t col = 0; col < shape[1]; ++col) {
                std::cout << data[row * strides[0] + col * strides[1]] << " ";
            }
            std::cout << std::endl;
        }
    }
};

