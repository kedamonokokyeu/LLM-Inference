#include <gtest/gtest.h>

#include "ops.h"
#include "tensor.h"
#include "gpt2.h"
#include "tensor_io.h"
#include "layers.h"
#include "tokenizer.h"
#include "generate.h"
#include "sampling.h"

#include <fstream>
#include <string>


#include <algorithm>

TEST(MatmulTest, TwoByThreeTimesThreeByTwo) {
    Tensor left({2, 3});
    left.data = {1, 2, 3,
                 4, 5, 6};
    Tensor right({3, 2});
    right.data = {7, 8,
                  9, 10,
                  11, 12};

    Tensor product = matmul(left, right);

    ASSERT_EQ(product.shape, (std::vector<std::size_t>{2, 2}));
    EXPECT_FLOAT_EQ(product.at(0, 0), 58.0f);
    EXPECT_FLOAT_EQ(product.at(0, 1), 64.0f);
    EXPECT_FLOAT_EQ(product.at(1, 0), 139.0f);
    EXPECT_FLOAT_EQ(product.at(1, 1), 154.0f);
}

TEST(MatmulTest, MismatchedInnerDimensionsThrows) {
    Tensor left({2, 3});
    Tensor right({2, 2});
    EXPECT_THROW(matmul(left, right), std::invalid_argument);
}

TEST(AddTest, AddsElementwise) {
    Tensor left({2, 2});
    left.data = {1, 2, 3, 4};
    Tensor right({2, 2});
    right.data = {10, 20, 30, 40};

    Tensor sum = add(left, right);

    EXPECT_EQ(sum.data, (std::vector<float>{11, 22, 33, 44}));
}

TEST(AddTest, MismatchedShapesThrows) {
    Tensor left({2, 3});
    Tensor right({3, 2});
    EXPECT_THROW(add(left, right), std::invalid_argument);
}

TEST(ScaleTest, MultipliesEveryElement) {
    Tensor input({3});
    input.data = {1.0f, -2.0f, 0.5f};

    Tensor scaled = scale(input, 4.0f);

    EXPECT_EQ(scaled.shape, input.shape);
    EXPECT_EQ(scaled.data, (std::vector<float>{4.0f, -8.0f, 2.0f}));
}

TEST(MatmulTest, MatchesPyTorch) {
    std::ifstream file(std::string(REFERENCE_DIR) + "/matmul_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_matmul_reference.py";

    Tensor left = read_tensor(file);
    Tensor right = read_tensor(file);
    Tensor expected = read_tensor(file);

    Tensor actual = matmul(left, right);

    ASSERT_EQ(actual.shape, expected.shape);
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        EXPECT_NEAR(actual.data[i], expected.data[i], 1e-5f) << "at flat index " << i;
    }
}

TEST(LayernormTest, NormalizesEachRow) {
    Tensor input({2, 3});
    input.data = {1, 2, 3,
                  10, 10, 10};
    Tensor weight({3});
    weight.data = {1, 1, 1};
    Tensor bias({3});
    bias.data = {0, 0, 0};

    Tensor output = layernorm(input, weight, bias);

    // Row 0: mean 2, variance 2/3, so (x - 2) / sqrt(2/3) = -1.2247, 0, 1.2247
    EXPECT_NEAR(output.at(0, 0), -1.2247f, 1e-4f);
    EXPECT_NEAR(output.at(0, 1), 0.0f, 1e-4f);
    EXPECT_NEAR(output.at(0, 2), 1.2247f, 1e-4f);
    // Row 1: every value equals the mean, so every output is 0
    EXPECT_NEAR(output.at(1, 0), 0.0f, 1e-4f);
}

TEST(LayernormTest, MatchesPyTorchWithGpt2Weights) {
    std::ifstream file(std::string(REFERENCE_DIR) + "/layernorm_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_layernorm_reference.py";

    Tensor input = read_tensor(file);
    Tensor weight = read_tensor(file);
    Tensor bias = read_tensor(file);
    Tensor expected = read_tensor(file);

    Tensor actual = layernorm(input, weight, bias);

    ASSERT_EQ(actual.shape, expected.shape);
    float max_error = 0.0f;
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        max_error = std::max(max_error, std::abs(actual.data[i] - expected.data[i]));
    }
    std::cout << "layernorm max error vs PyTorch" << max_error << std::endl;
    EXPECT_LT(max_error, 1e-4f);
}

TEST(GeluTest, MatchesPyTorchTanhApproximation) {
    Tensor input({1, 6});
    input.data = {-3.0f, -1.0f, 0.0f, 0.5f, 1.0f, 3.0f};

    Tensor output = gelu(input);

    // From torch.nn.functional.gelu(x, approximate="tanh")
    std::vector<float> expected = {-0.0036374f, -0.1588080f, 0.0f, 0.3457140f, 0.8411920f, 2.9963627f};
    ASSERT_EQ(output.shape, input.shape);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(output.data[i], expected[i], 1e-6f);
    }
}

TEST(SoftmaxTest, RowsBecomeProbabilities) {
    Tensor input({2, 3});
    input.data = {1.0f, 2.0f, 3.0f,
                  1000.0f, 1001.0f, 1002.0f};

    Tensor output = softmax_rows(input);

    // From torch.softmax(torch.tensor([1., 2., 3.]), dim=0)
    EXPECT_NEAR(output.at(0, 0), 0.0900306f, 1e-6f);
    EXPECT_NEAR(output.at(0, 1), 0.2447285f, 1e-6f);
    EXPECT_NEAR(output.at(0, 2), 0.6652410f, 1e-6f);
    // Same gaps, so same answer. Without subtracting the max, exp(1000) = inf and this gives NaN.
    EXPECT_NEAR(output.at(1, 0), 0.0900306f, 1e-6f);
    EXPECT_NEAR(output.at(1, 2), 0.6652410f, 1e-6f);
}

TEST(LinearTest, MatmulThenAddBiasToEveryRow) {
    Tensor input({2, 3});
    input.data = {1.0f, 2.0f, 3.0f,
                  4.0f, 5.0f, 6.0f};
    Tensor weight({3, 2});
    weight.data = {1.0f, 0.0f,
                   0.0f, 1.0f,
                   1.0f, 1.0f};
    Tensor bias({2});
    bias.data = {10.0f, 20.0f};

    Tensor output = linear(input, weight, bias);

    // input @ weight = [[4, 5], [10, 11]], then + [10, 20] on each row
    ASSERT_EQ(output.shape, (std::vector<std::size_t>{2, 2}));
    EXPECT_FLOAT_EQ(output.at(0, 0), 14.0f);
    EXPECT_FLOAT_EQ(output.at(0, 1), 25.0f);
    EXPECT_FLOAT_EQ(output.at(1, 0), 20.0f);
    EXPECT_FLOAT_EQ(output.at(1, 1), 31.0f);
}

TEST(LinearTest, WrongBiasSizeThrows) {
    Tensor input({2, 3});
    Tensor weight({3, 2});
    Tensor bias({5});
    EXPECT_THROW(linear(input, weight, bias), std::invalid_argument);
}

TEST(TransposeTest, SwapsRowsAndColumns) {
    Tensor input({2, 3});
    input.data = {1.0f, 2.0f, 3.0f,
                  4.0f, 5.0f, 6.0f};

    Tensor output = transpose(input);

    ASSERT_EQ(output.shape, (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(output.data, (std::vector<float>{1.0f, 4.0f,
                                               2.0f, 5.0f,
                                               3.0f, 6.0f}));
}

TEST(SliceColumnsTest, CopiesTheRequestedColumns) {
    Tensor input({2, 4});
    input.data = {1.0f, 2.0f, 3.0f, 4.0f,
                  5.0f, 6.0f, 7.0f, 8.0f};

    Tensor output = slice_columns(input, 1, 2);

    ASSERT_EQ(output.shape, (std::vector<std::size_t>{2, 2}));
    EXPECT_EQ(output.data, (std::vector<float>{2.0f, 3.0f,
                                               6.0f, 7.0f}));
    EXPECT_THROW(slice_columns(input, 3, 2), std::out_of_range);
}

TEST(AttentionHeadTest, MatchesPyTorchCausalAttention) {
    Tensor query({3, 2});
    query.data = {1.0f, 0.0f,
                  0.0f, 1.0f,
                  1.0f, 1.0f};
    Tensor key({3, 2});
    key.data = {1.0f, 0.0f,
                1.0f, 1.0f,
                0.0f, 2.0f};
    Tensor value({3, 2});
    value.data = {1.0f, 2.0f,
                  3.0f, 4.0f,
                  5.0f, 6.0f};

    Tensor output = attention_head(query, key, value);

    // from F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ASSERT_EQ(output.shape, (std::vector<std::size_t>{3, 2}));
    // token 0 can only see itself, so it gets exactly value row 0
    EXPECT_NEAR(output.at(0, 0), 1.0f, 1e-5f);
    EXPECT_NEAR(output.at(0, 1), 2.0f, 1e-5f);
    EXPECT_NEAR(output.at(1, 0), 2.3395231f, 1e-5f);
    EXPECT_NEAR(output.at(1, 1), 3.3395231f, 1e-5f);
    EXPECT_NEAR(output.at(2, 0), 3.4066725f, 1e-5f);
    EXPECT_NEAR(output.at(2, 1), 4.4066725f, 1e-5f);
}

TEST(MultiHeadAttentionTest, MatchesPyTorchWithGpt2Weights) {
    std::ifstream file(std::string(REFERENCE_DIR) + "/attention_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_attention_reference.py";

    Tensor input = read_tensor(file);
    Tensor qkv_weight = read_tensor(file);
    Tensor qkv_bias = read_tensor(file);
    Tensor proj_weight = read_tensor(file);
    Tensor proj_bias = read_tensor(file);
    Tensor expected = read_tensor(file);

    Tensor actual = multi_head_attention(input, qkv_weight, qkv_bias, proj_weight, proj_bias, 12);

    ASSERT_EQ(actual.shape, expected.shape);
    float max_error = 0.0f;
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        max_error = std::max(max_error, std::abs(actual.data[i] - expected.data[i]));
    }
    std::cout << "attention max error vs PyTorch: " << max_error << std::endl;
    EXPECT_LT(max_error, 1e-3f);
}

// largest absolute difference between two same-sized tensors
float max_abs_difference(const Tensor& actual, const Tensor& expected) {
    float max_error = 0.0f;
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        max_error = std::max(max_error, std::abs(actual.data[i] - expected.data[i]));
    }
    return max_error;
}

TEST(MlpTest, MatchesPyTorchWithGpt2Weights) {
    std::ifstream file(std::string(REFERENCE_DIR) + "/mlp_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_mlp_reference.py";

    Tensor input = read_tensor(file);
    Tensor fc_weight = read_tensor(file);
    Tensor fc_bias = read_tensor(file);
    Tensor proj_weight = read_tensor(file);
    Tensor proj_bias = read_tensor(file);
    Tensor expected = read_tensor(file);

    Tensor actual = mlp(input, fc_weight, fc_bias, proj_weight, proj_bias);

    ASSERT_EQ(actual.shape, expected.shape);
    float max_error = max_abs_difference(actual, expected);
    std::cout << "mlp max error vs PyTorch: " << max_error << std::endl;
    EXPECT_LT(max_error, 1e-3f);
}

TEST(TransformerBlockTest, MatchesPyTorchBlockZero) {
    std::ifstream file(std::string(REFERENCE_DIR) + "/block_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_block_reference.py";
    Tensor input = read_tensor(file);
    Tensor expected = read_tensor(file);

    WeightMap weights = load_weights(std::string(REFERENCE_DIR) + "/gpt2_weights.bin");

    Tensor actual = transformer_block(input, weights, 0);

    ASSERT_EQ(actual.shape, expected.shape);
    float max_error = max_abs_difference(actual, expected);
    std::cout << "block 0 max error vs PyTorch: " << max_error << std::endl;
    EXPECT_LT(max_error, 1e-3f);
}

TEST(Gpt2ForwardTest, LogitsMatchPyTorch) {
    /*
    Test takes a while. Debug mode preserves more info (easier to inspect variables, set breakpoints, trace errors).
    Release mode (optimizes for speed, but removes variables, insrtuctions rearranged, edbugging becomes harder).
    */
    std::ifstream file(std::string(REFERENCE_DIR) + "/logits_case.bin", std::ios::binary);
    ASSERT_TRUE(file) << "missing file: run reference/make_logits_reference.py";
    Tensor token_ids_as_floats = read_tensor(file);
    Tensor expected = read_tensor(file);

    std::vector<std::size_t> token_ids;
    for (float value : token_ids_as_floats.data) {
        token_ids.push_back(static_cast<std::size_t>(value));
    }

    WeightMap weights = load_weights(std::string(REFERENCE_DIR) + "/gpt2_weights.bin");
    Tensor actual = gpt2_forward(token_ids, weights);

    ASSERT_EQ(actual.shape, expected.shape);
    float max_error = max_abs_difference(actual, expected);
    std::cout << "logits max error vs PyTorch: " << max_error << std::endl;
    EXPECT_LT(max_error, 1e-2f);

    // the highest-scoring token after the last position is the model's prediction
    std::size_t last = token_ids.size() - 1;
    std::size_t best_token = 0;
    for (std::size_t v = 1; v < actual.shape[1]; ++v) {
        if (actual.at(last, v) > actual.at(last, best_token)) {
            best_token = v;
        }
    }
    std::cout << "predicted next token id: " << best_token << std::endl;
}

TEST(TokenizerTest, DecodesTokenIdsToText) {
    std::vector<std::string> vocab = load_vocab(std::string(REFERENCE_DIR) + "/gpt2_vocab.bin");

    ASSERT_EQ(vocab.size(), 50257u);
    EXPECT_EQ(vocab[1757], " John");
    EXPECT_EQ(decode({15496, 11, 616, 1438, 318, 1757}, vocab), "Hello, my name is John"); // got from make_logits_reference.py
}

TEST(GenerateTest, GreedyMatchesPyTorch) {
    WeightMap weights = load_weights(std::string(REFERENCE_DIR) + "/gpt2_weights.bin");
    std::vector<std::string> vocab = load_vocab(std::string(REFERENCE_DIR) + "/gpt2_vocab.bin");

    std::vector<std::size_t> prompt = {15496, 11, 616, 1438, 318}; // "Hello, my name is"
    std::vector<std::size_t> generated = generate_greedy(prompt, 5, weights);

    std::vector<std::size_t> expected = {15496, 11, 616, 1438, 318, 1757, 13, 314, 1101, 257};
    std::cout << "generated: " << decode(generated, vocab) << std::endl;
    EXPECT_EQ(generated, expected);
}

TEST(SamplingTest, TopKOfOneIsGreedy) {
    Tensor logits({1, 4});
    logits.data = {0.5f, 2.0f, -1.0f, 1.9f};
    std::mt19937 rng(42);
    for (int trial = 0; trial < 100; ++trial) {
        EXPECT_EQ(sample_last_row(logits, 1.0f, 1, rng), 1u);
    }
}

TEST(SamplingTest, NeverPicksOutsideTopK) {
    Tensor logits({1, 4});
    logits.data = {0.5f, 2.0f, -1.0f, 1.9f};  // top 2 are ids 1 and 3
    std::mt19937 rng(42);
    for (int trial = 0; trial < 1000; ++trial) {
        std::size_t token = sample_last_row(logits, 1.0f, 2, rng);
        EXPECT_TRUE(token == 1 || token == 3);
    }
}

TEST(SamplingTest, FrequenciesMatchProbabilities) {
    Tensor logits({1, 2});
    logits.data = {std::log(0.7f), std::log(0.3f)};  // softmax gives exactly 0.7 / 0.3
    std::mt19937 rng(42);
    int num_trials = 20000;
    int count_token_0 = 0;
    for (int trial = 0; trial < num_trials; ++trial) {
        if (sample_last_row(logits, 1.0f, 2, rng) == 0) {
            ++count_token_0;
        }
    }
    float frequency = static_cast<float>(count_token_0) / num_trials;
    EXPECT_NEAR(frequency, 0.7f, 0.02f);
}

TEST(SamplingTest, SameSeedSameText) {
    WeightMap weights = load_weights(std::string(REFERENCE_DIR) + "/gpt2_weights.bin");
    std::vector<std::string> vocab = load_vocab(std::string(REFERENCE_DIR) + "/gpt2_vocab.bin");
    std::vector<std::size_t> prompt = {15496, 11, 616, 1438, 318};  // "Hello, my name is"

    std::vector<std::size_t> first = generate_sampled(prompt, 8, weights, 0.8f, 40, 123);
    std::vector<std::size_t> second = generate_sampled(prompt, 8, weights, 0.8f, 40, 123);
    std::cout << "sampled: " << decode(first, vocab) << std::endl;
    EXPECT_EQ(first, second);
}

TEST(PretokenizeTest, SplitsLikeGpt2Regex) {
    // expected splits from Hugging Face's GPT-2 pre-tokenizer
    EXPECT_EQ(pretokenize("Hello, my name is John."),
              (std::vector<std::string>{"Hello", ",", " my", " name", " is", " John", "."}));
    EXPECT_EQ(pretokenize("I don't   know"),
              (std::vector<std::string>{"I", " don", "'t", "  ", " know"}));
    EXPECT_EQ(pretokenize("a\n\nwhy 123abc!!"),
              (std::vector<std::string>{"a", "\n", "\n", "why", " 123", "abc", "!!"}));
    EXPECT_EQ(pretokenize("end   "), (std::vector<std::string>{"end", "   "}));
    EXPECT_TRUE(pretokenize("").empty());
}

TEST(EncodeTest, MatchesGpt2Tokenizer) {
    std::vector<std::string> vocab = load_vocab(std::string(REFERENCE_DIR) + "/gpt2_vocab.bin");
    std::unordered_map<std::string, std::size_t> token_to_id = build_token_to_id(vocab);
    MergeRanks merge_ranks = load_merges(std::string(REFERENCE_DIR) + "/gpt2_merges.bin");

    // expected ids from Hugging Face: tokenizer.encode(text)
    EXPECT_EQ(encode("Hello, my name is", token_to_id, merge_ranks),
              (std::vector<std::size_t>{15496, 11, 616, 1438, 318}));
    EXPECT_EQ(encode("antidisestablishmentarianism", token_to_id, merge_ranks),
              (std::vector<std::size_t>{415, 29207, 44390, 3699, 1042}));

    // encode then decode must give back the exact text
    std::string text = "It's 3:45pm and we're   1,000 miles away!\n";
    EXPECT_EQ(decode(encode(text, token_to_id, merge_ranks), vocab), text);
}