"""
Decoding: Token IDs --> Text
Pre-tokenization: Split text into pieces like "Hello" and " world".

This section is BPE encoding, converting pieces into token IDs.
BPE uses learned rules to combine adjacent pieces, so this file is meant to export
these rules so the C++ engine performs the same merges as GPT-2 (otherwise, we get different token IDs).
"""

import json
import struct
from pathlib import Path

from transformers import AutoTokenizer

from export_vocab import unicode_to_bytes

def main():
    """
    For reference, the JSON structure from GPT2's tokenizer from Hugging Face looks like:
    {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
            "h": 71,
            "e": 68,
            "he": 1000
            },
            "merges": [
            "h e",          --> tells "h e" means join "h" and "e" into "he"
            "l l",          --> tells join "l" and "l" into "ll"
            "ll o"
            ]
        }
    }
        
    Essentially, we split the rules (like "h e" into "h" and "e")
    into a binary file that we can read so the C++ BPE implementation will look at adjacent pairs and merge 
    accordingly (it'll turn "h" and "e" into "he" when it looks at adjacent positions).
    """
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2") # loading pretrained tokenizer
    char_to_byte = unicode_to_bytes()
    merges = json.loads(tokenizer.backend_tokenizer.to_str())["model"]["merges"] # backend_tokenizer.to_str() converts tokenizer's internal config into a JSON string
    # retrieves the ordered list of BPE merge rules, extracts the merge rules from JSON structure via Hugging Face documentation

    output_path = Path(__file__).parent / "data" / "gpt2_merges.bin"
    with open(output_path, "wb") as file:
        file.write(struct.pack("<I", len(merges)))
        for merge in merges:
            left, right = merge.split(" ") if isinstance(merge, str) else merge   # checks if merge is a string, if it is split at space otherwise just use it
            for piece in (left, right):
                # look up its original byte value using char_to_byte, convert those values into a bytes object
                raw = bytes(char_to_byte[character] for character in piece)
                file.write(struct.pack("<I", len(raw))) # write into binary file
                file.write(raw)

    print(f"wrote {len(merges)} merges to {output_path}")
    print(f"first rule: {merges[0]!r}")


if __name__ == "__main__":
    main()