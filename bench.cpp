/*
Benchmark file; measures GPT-2 engine speed for generating text.
*/

#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "generate.h"
#include "gpt2.h"
#include "tensor_io.h"
#include "tokenizer.h"

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    /*
    Run corresponding program, the text GPT-2 should continue, and the number of new 
    tokens to generate (e.g., ./build/bench "The cat is" 10).
    */
    // argc = number of command-line arguments
    // argv = array of command-line arguments
    // defaults, overridden by command-line arguments if given
    std::string prompt = "Hello, my name is";
    std::size_t num_new_tokens = 20;
    if (argc > 1) {
        prompt = argv[1];
    }
    if (argc > 2) {
        num_new_tokens = std::stoul(argv[2]);
    }

    Clock::time_point load_start = Clock::now();
    WeightMap weights = load_weights(std::string(REFERENCE_DIR) + "/gpt2_weights.bin");
    std::vector<std::string> vocab = load_vocab(std::string(REFERENCE_DIR) + "/gpt2_vocab.bin");
    std::unordered_map<std::string, std::size_t> token_to_id = build_token_to_id(vocab);
    MergeRanks merge_ranks = load_merges(std::string(REFERENCE_DIR) + "/gpt2_merges.bin");
    std::cout << "load: " << seconds_since(load_start) << " s\n";

    std::vector<std::size_t> token_ids = encode(prompt, token_to_id, merge_ranks);
    std::size_t prompt_length = token_ids.size();

    // time every step separately: without a KV cache each step reruns the whole sequence,
    // so later steps are slower than earlier ones
    std::vector<double> step_seconds;
    Clock::time_point generate_start = Clock::now();
    for (std::size_t step = 0; step < num_new_tokens; ++step) {
        // generate the requested number of tokens
        Clock::time_point step_start = Clock::now();
        Tensor logits = gpt2_forward(token_ids, weights);  // run GPT-2
        token_ids.push_back(argmax_last_row(logits));      // select next token; find highest-scoring token, append its ID to sequence
        step_seconds.push_back(seconds_since(step_start)); // record time
    }
    double total_seconds = seconds_since(generate_start);

    std::cout << "text: " << decode(token_ids, vocab) << "\n";
    std::cout << "prompt tokens: " << prompt_length << ", new tokens: " << num_new_tokens << "\n";
    if (num_new_tokens > 0) {
        std::cout << "first step: " << step_seconds.front() * 1000 << " ms, "
                  << "last step: " << step_seconds.back() * 1000 << " ms\n";
        std::cout << "generation: " << num_new_tokens / total_seconds << " tokens/sec\n";
    }
    return 0;
}