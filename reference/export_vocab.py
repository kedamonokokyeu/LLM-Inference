"""
Export GPT-2's vocabulary to the reference/data/gpt2_vocab.bin. C++ turns token ids back into text.
"""

import struct
from pathlib import Path
from transformers import AutoTokenizer

def unicode_to_bytes():
    """
    GPT-2 stores each byte 0-255 as a printable character. 
    Builds reverse map: printable character -> original byte.
    printable: stores original byte values (0-255)
    characters: stores Unicode character codes used to represent those bytes in GPT-2
    """
    # 33 - 126: common printable ASCII characters
    # 161 - 172: additional printable characters
    # 174 - 255: more printable characters
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    characters = printable[:] # independent copy of printable
    next_unused = 0

    for byte in range(256):
        if byte not in printable:
            # for every byte not included, add original byte number to printable
            # assign it a new unicode number starting at 256
            printable.append(byte)
            characters.append(256 + next_unused)
            next_unused += 1
    return {
        chr(character): byte
        for byte, character in zip(printable, characters)
        }

def main():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2") # GPT-2's pretrained tokenizer
    char_to_byte = unicode_to_bytes() # reverse byte mapping

    # generate token IDs for tokens in vocabulary, and then retrieve the token corresponding to each ID
    # stores the vocabulary in token ID order, so each ID can be mapped to corresponding text
    tokens = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))

    output_path = Path(__file__).parent / "data" / "gpt2_vocab.bin"
    with open(output_path, "wb") as file:
        file.write(struct.pack("<I", len(tokens)))
        for token in tokens:
            raw = bytes(char_to_byte[character] for character in token)
            file.write(struct.pack("<I", len(raw)))
            file.write(raw)

    print(f"wrote {len(tokens)} tokens to {output_path}")
    print(f"example: id 1757 is {tokens[1757]!r} -> raw bytes {bytes(char_to_byte[c] for c in tokens[1757])!r}")


if __name__ == "__main__":
    main()