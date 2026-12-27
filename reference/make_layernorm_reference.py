"""
Write a layernorm test case using GPT-2's real block-0 ln_1 weights
to reference/data/layernorm_case.bin.

Tensors in order: input, weight, bias, expected (same format as matmul_case.bin).
"""

from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from make_matmul_reference import write_tensor


def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    layer = model.transformer.h[0].ln_1

    torch.manual_seed(0)
    input = torch.randn(5, 768) * 3.0 + 1.0
    with torch.no_grad():
        expected = layer(input)

    output_path = Path(__file__).parent / "data" / "layernorm_case.bin"
    with open(output_path, "wb") as file:
        for tensor in (input, layer.weight, layer.bias, expected):
            write_tensor(file, tensor.detach())
    print(f"wrote {output_path}, epsilon = {layer.eps}")


if __name__ == "__main__":
    main()