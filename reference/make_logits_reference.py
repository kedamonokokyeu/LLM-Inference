"""
Test cases to verify that C++ GPT-2 engine has same predictions as PyTorch.
Attention, MLP, transformer blocks already been tested.
"""

from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from make_matmul_reference import write_tensor

def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")

    prompt = "Hello, my name is"
    token_ids = tokenizer(prompt, return_tensors="pt").input_ids  # convert sentence into token IDs [1, num_tokens]
    with torch.no_grad():
        logits = model(token_ids).logits[0]  # GPT-2 forward pass

    next_token = int(logits[-1].argmax())
    print(f"token ids: {token_ids[0].tolist()}")
    print(f"PyTorch's next token: {next_token} = {tokenizer.decode([next_token])!r}") # converting token IDs into readable text

    output_path = Path(__file__).parent / "data" / "logits_case.bin"
    with open(output_path, "wb") as file:
        write_tensor(file, token_ids[0].float())
        write_tensor(file, logits)
        print(f"wrote {output_path}")

if __name__ == "__main__":
    main()

