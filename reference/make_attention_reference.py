"""
Multi-head attention. Applying the linear layer to each embedding.
Takes input (768 numbers per token -- the embeddings), uses a linear layer to generate Q, K, and V,
splits the sets into 12 groups of 64 numbers, and calls attention_head() 12 times.

Combine the 12 outputs into 768 numbers, and apply the final linear layer.
"""

from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from make_matmul_reference import write_tensor


def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    attention = model.transformer.h[0].attn

    torch.manual_seed(0)
    test_input = torch.randn(5, 768)
    with torch.no_grad():
        # module expects a batch dimension: [1, 5, 768]. [0] takes the output, [0] drops the batch.
        expected = attention(test_input.unsqueeze(0))[0][0]

    output_path = Path(__file__).parent / "data" / "attention_case.bin"
    with open(output_path, "wb") as file:
        for tensor in (test_input,
                       attention.c_attn.weight, attention.c_attn.bias,
                       attention.c_proj.weight, attention.c_proj.bias,
                       expected):
            write_tensor(file, tensor.detach())
    print(f"wrote {output_path}, expected shape = {tuple(expected.shape)}")


if __name__ == "__main__":
    main()