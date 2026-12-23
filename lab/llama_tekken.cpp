// llama.cpp's tekken pre-tokenizers, for `python -I lab/tekken.py`: `cats` prints the categories its regex reads of
// every code point (llama_vocab_regex_dsl::cats_from_cpt, as ranges "start bits"), and `split tekken|tekken-num3` prints
// the pieces of each text read from stdin, texts separated by a 0 byte, as JSON lines {"text": ..., "pieces": [byte
// lengths]}. Built against llama.cpp's libllama: results/nemochonk-nano.md has the line.
#include "llama-vocab.h"
#include "llama-vocab-regex.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>
static void quote(const std::string & s) {
    putchar('"');
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}
int main(int argc, char ** argv) {
    if (argc >= 2 && !strcmp(argv[1], "cats")) {
        uint32_t last = 0xFFFFFFFF;
        for (uint32_t c = 0; c < 0x110000; c++) {
            uint32_t k = llama_vocab_regex_dsl::cats_from_cpt(c);
            if (k != last) { printf("%u %u\n", c, k); last = k; }
        }
        return 0;
    }
    if (argc < 3 || strcmp(argv[1], "split")) { fprintf(stderr, "usage: llama_tekken cats | split tekken|tekken-num3\n"); return 2; }
    auto pre = llama_vocab_get_bpe_pre(!strcmp(argv[2], "tekken-num3") ? LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 : LLAMA_VOCAB_PRE_TYPE_TEKKEN);
    std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    size_t at = 0;
    while (at < all.size()) {
        size_t end = all.find('\0', at);
        if (end == std::string::npos) end = all.size();
        std::string text = all.substr(at, end - at);
        at = end + 1;
        auto pieces = llama_vocab_regex_split(text, pre.regexes, false);
        printf("{\"text\": "); quote(text); printf(", \"pieces\": [");
        for (size_t i = 0; i < pieces.size(); i++) printf("%s%zu", i ? ", " : "", pieces[i].size());
        printf("]}\n");
    }
}
