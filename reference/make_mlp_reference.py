"""
MLP (Multilayer Perceptron) -- small NN that processes each token's info and attention.
Attention: lets each token gather relevant info from earlier tokens.
MLP: model nonlinear relationships that single-layer perceptrons cannot.

Tensors in order: input, fc_weight, fc_bias, proj_weight, proj_bias, expected.
"""

from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from make_matmul_reference import write_tensor


def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    mlp = model.transformer.h[0].mlp # first transformer block, selecting that block's MLP

    torch.manual_seed(0)
    test_input = torch.randn(5, 768)  # generating fake token representations
    with torch.no_grad():
        expected = mlp(test_input)

    # saving inputs, weights, and expected output
    # prouces correct result vi GPT-2's real weights, to compare against implementation
    output_path = Path(__file__).parent / "data" / "mlp_case.bin"
    with open(output_path, "wb") as file:
        for tensor in (test_input,
                       mlp.c_fc.weight, mlp.c_fc.bias,
                       mlp.c_proj.weight, mlp.c_proj.bias,
                       expected):
            write_tensor(file, tensor.detach())
    print(f"wrote {output_path}, activation = {model.config.activation_function}")


if __name__ == "__main__":
    main()