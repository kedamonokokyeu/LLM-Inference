"""
Testing C++ transformer block against PyTorch's GPT-2 implementation.
"""

from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from make_matmul_reference import write_tensor


def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    block = model.transformer.h[0]

    torch.manual_seed(0)
    test_input = torch.randn(5, 768)
    with torch.no_grad():
        output = block(test_input.unsqueeze(0))
        # some transformers are a tuple, others are just the tensor.
        if isinstance(output, tuple):
            output = output[0]
        expected = output[0]

    output_path = Path(__file__).parent / "data" / "block_case.bin"
    with open(output_path, "wb") as file:
        write_tensor(file, test_input)
        write_tensor(file, expected)
    print(f"wrote {output_path}, expected shape = {tuple(expected.shape)}")


if __name__ == "__main__":
    main()