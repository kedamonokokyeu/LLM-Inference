"""
Export GPT-2 small's pretrained weights to reference/data/gpt2_weights.bin.

File format (little-endian):
    uint32 num_tensors
    then for each tensor:
        uint32 name_length, then the name as UTF-8 bytes
        uint32 num_dims, then num_dims x uint32 sizes, then float32 values (row-major)
"""

import struct
from pathlib import Path

from transformers import GPT2LMHeadModel


def write_uint32(file, value):
    # takes in integer and writes it into binary file using 4 bytes (no need for struct.pack())
    file.write(struct.pack("<I", value))


def write_named_tensor(file, name, tensor):
    # write one tensor + name (models can contain different weight tensors,
    # so the name tells which tensor for which part of the model)
    name_bytes = name.encode("utf-8")  # convert name into bytes
    write_uint32(file, len(name_bytes))
    file.write(name_bytes)

    tensor = tensor.detach().contiguous().float()  # don't need gradient tracking
    write_uint32(file, tensor.dim())
    for size in tensor.shape:
        write_uint32(file, size)
    file.write(tensor.numpy().tobytes())


def main():
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")

    # lm_head.weight is the same matrix as transformer.wte.weight, so skipping it 
    weights = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }

    output_path = Path(__file__).parent / "data" / "gpt2_weights.bin"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "wb") as file:
        write_uint32(file, len(weights))    # total number of tensors
        for name, tensor in weights.items():
            write_named_tensor(file, name, tensor)   # name length, name, # of dimensions, shape, numerical value

    total_params = sum(tensor.numel() for tensor in weights.values()) 
    print(f"wrote {len(weights)} tensors, {total_params:,} parameters to {output_path}")
    for name in list(weights)[:6]:
        print(f"  {name}: {tuple(weights[name].shape)}")


if __name__ == "__main__":
    main()