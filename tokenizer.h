/*
GPT-2 tokenizer, decode direction: token ids -> text.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tensor_io.h"

// vocab[id] = the raw bytes of token id (e.g., vocab[1757] == " John")
inline std::vector<std::string> load_vocab(const std::string& path) {
    /*
    Loads GPT-2's vocabulary from the binary file.
    */
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open vocab file: " + path);
    }
    std::uint32_t num_tokens = read_uint32(file);
    std::vector<std::string> vocab;
    vocab.reserve(num_tokens);          // reserves enough memory for all tokens for this vector of strings
    for (std::uint32_t i = 0; i < num_tokens; ++i) {
        vocab.push_back(read_string(file));              //  adds an element 
    }
    return vocab;
}

inline std::string decode(const std::vector<std::size_t>& token_ids, const std::vector<std::string>& vocab) {
    std::string text;
    for (std::size_t token : token_ids) {
        text += vocab.at(token);
    }
    return text;
}

// pre-tokenization (first step of GPT-2's BPE encoding process)
// split sentences into smaller pieces before BPE conerts them into token IDs
inline bool is_space_byte(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' ||
           c == '\r' || c == '\v' || c == '\f';
}

inline bool is_letter_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') || c >= 128;
}

inline bool is_digit_byte(unsigned char c) {
    return c >= '0' && c <= '9';
}

enum class ByteClass { Space, Letter, Digit, Other }; // Other = punctuation, symbols, etc.

inline ByteClass byte_class(unsigned char c) {
    if (is_space_byte(c)) return ByteClass::Space;
    if (is_letter_byte(c)) return ByteClass::Letter;
    if (is_digit_byte(c)) return ByteClass::Digit;
    return ByteClass::Other;
}
  
// identify common English contraction suffixes so the tokenizer can split correctly before BPE encoding
inline std::size_t contraction_length(const std::string& text, std::size_t pos) {
    /*
    contraction_length() returns a length. Then, via substr(), we extract the '... part. Then it's saved
    as a separate piece for BPE encoding.
    */
    if (text[pos] != '\'' || pos + 1 >= text.size()) return 0;
    char next = text[pos + 1];
    if (next == 's' || next == 't' || next == 'm' || next == 'd') return 2;
    if (pos + 2 < text.size()) {
        std::string two = text.substr(pos + 1, 2);
        if (two == "re" || two == "ve" || two == "ll") return 3;
    }
    return 0;
}

inline std::vector<std::string> pretokenize(const std::string& text) {
    /*
    Splits sentences into smaller pieces before BPE encoding.
    Then, return the pieces so BPE can merge.
    */
    std::vector<std::string> words;
    std::size_t pos = 0;
    std::size_t length = text.size();
    while (pos < length) {
        std::size_t start = pos;
        unsigned char c = text[pos];

        if (std::size_t n = contraction_length(text, pos); n > 0) {
            pos += n;
        } else if (!is_space_byte(c) || (c == ' ' && pos + 1 < length && !is_space_byte(text[pos + 1]))) {
            // a run of one class, optionally with ONE leading space glued on (" world")
            if (c == ' ') ++pos;
            ByteClass run_class = byte_class(text[pos]);
            while (pos < length && byte_class(text[pos]) == run_class) ++pos;
        } else {
            // whitespace run; if a word follows, leave the last space char for it
            // this is because GPT-2 can treat "hello" and " hello" as different tokens
            while (pos < length && is_space_byte(text[pos])) ++pos;
            if (pos < length && pos - start > 1) --pos;
        }
        words.push_back(text.substr(start, pos - start));   // extracts the characters from start to pos, then adds the subsequent piece to the vector
    }
    return words;
}

// stores two pieces that can be merged (key) and the rule's priority/rank (value)
using MergeRanks = std::map<std::pair<std::string, std::string>, std::size_t>;

inline MergeRanks load_merges(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open merges file: " + path);
    }
    std::uint32_t num_merges = read_uint32(file);
    MergeRanks merge_ranks;
    for (std::uint32_t rank = 0; rank < num_merges; ++rank) {
        // GPT-2's merge rules already stored in priority orer, so the rank is just order of appearance
        std::string left = read_string(file);
        std::string right = read_string(file);
        merge_ranks[{left, right}] = rank;
    }
    return merge_ranks;
}

// inverse of vocab: token text -> id
inline std::unordered_map<std::string, std::size_t> build_token_to_id(const std::vector<std::string>& vocab) {
    std::unordered_map<std::string, std::size_t> token_to_id;
    for (std::size_t id = 0; id < vocab.size(); ++id) {
        token_to_id[vocab[id]] = id;
    }
    return token_to_id;
}

inline std::vector<std::string> bpe_word(const std::string& word, const MergeRanks& merge_ranks) {
    /*
    Takes a piece of text and repeatedly joins adjacent pieces according to GPT-2's learned BPE merge rules.
    */
    std::vector<std::string> pieces;
    for (char byte : word) {
        pieces.push_back(std::string(1, byte));  // one piece per byte to start
    }
    while (pieces.size() > 1) { // continue applying merges until no more valid merges are possible
        // find the adjacent pair with the lowest rank
        std::size_t best_rank = std::numeric_limits<std::size_t>::max();
        std::size_t best_index = 0;
        for (std::size_t i = 0; i + 1 < pieces.size(); ++i) {
            auto found = merge_ranks.find({pieces[i], pieces[i + 1]});   // check every adjacent pair
            if (found != merge_ranks.end() && found->second < best_rank) {
                // if this pair ahs a merge rule, and the rank has a higher priority than the best one found...
                best_rank = found->second;
                best_index = i;
            }
        }
        if (best_rank == std::numeric_limits<std::size_t>::max()) {
            break;  // no pair can merge, so this is done
        }
        // join every occurrence of that pair, scanning left to right
        std::string left = pieces[best_index];
        std::string right = pieces[best_index + 1];
        std::vector<std::string> merged;
        for (std::size_t i = 0; i < pieces.size(); ++i) {
            if (i + 1 < pieces.size() && pieces[i] == left && pieces[i + 1] == right) {
                merged.push_back(left + right);
                ++i;  // skip the right half, it's now part of the merged piece
            } else {
                merged.push_back(pieces[i]);
            }
        }
        pieces = std::move(merged);
    }
    return pieces;
}

inline std::vector<std::size_t> encode(const std::string& text,
                                       const std::unordered_map<std::string, std::size_t>& token_to_id,
                                       const MergeRanks& merge_ranks) {
    std::vector<std::size_t> token_ids; // will contain the final token IDs (complete sequence)

    for (const std::string& word : pretokenize(text)) {
        // split each sentence into words
        for (const std::string& piece : bpe_word(word, merge_ranks)) {
            // apply BPE to each word
            token_ids.push_back(token_to_id.at(piece));  // every final piece is in the vocab
        }
    }
    return token_ids;
}