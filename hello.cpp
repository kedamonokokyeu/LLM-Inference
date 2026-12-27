#include <iostream>
#include <string>
#include <unordered_map>

#include "tensor.h"
#include "tensor_io.h"

int main() {
    std::unordered_map<std::string, Tensor> weights =
        load_weights("reference/data/gpt2_weights.bin");
    std::cout << "loaded " << weights.size() << " tensors" << std::endl;

    std::size_t total_params = 0;
    for (const auto& [name, tensor] : weights) {
        total_params += tensor.data.size();
    }
    std::cout << "total parameters: " << total_params << std::endl;

    const Tensor& token_embedding = weights.at("transformer.wte.weight");
    std::cout << "wte shape: " << token_embedding.shape[0] << " x " << token_embedding.shape[1] << std::endl;
    std::cout << "wte first value: " << token_embedding.data[0] << std::endl;
    return 0;
}