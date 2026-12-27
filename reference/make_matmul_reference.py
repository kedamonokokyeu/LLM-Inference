"""
Matmul test cases computed via PyTorch.
Reference for the operations built in C++.
Reference testing (Pytorch makes the test data to cross-check with the C++ engine's computations).
"""

import struct
from pathlib import Path

import torch

def write_tensor(file, tensor):
    tensor = tensor.contiguous().to(torch.float32) # ensures tensor's elements stored in continuous block of memory
    # converting into binary to communicate with C++
    file.write(struct.pack("<I", tensor.dim()))
    file.write(struct.pack(f"<{tensor.dim()}I", *tensor.shape))
    file.write(tensor.numpy().tobytes())  # write those bytes into the file 

def main():
    torch.manual_seed(0)  # for reproducible results
    left = torch.randn(4, 5) # matrix w/ 4 rows, 5 columns, 20 random numbers
    right = torch.randn(5, 3) # 5 rows, 3 columns, 15 random numbers
    expected = left @ right

    output_path = Path(__file__).parent / "data" / "matmul_case.bin"
    output_path.parent.mkdir(exist_ok=True) # don't raise error if directory already exists
    with open(output_path, "wb") as file:
        # writing in binary mode 
        for tensor in (left, right, expected):
            write_tensor(file, tensor)
        print(f"wrote {output_path}")
        print(expected)

if __name__ == "__main__":
    main()
