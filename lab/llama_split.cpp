// llama.cpp's llama3 split (the pre-tokenizer glm4's) of each text read from stdin, texts separated by a 0 byte, printed
// as JSON lines {"text": ..., "pieces": [byte lengths]}, for `python -I lab/glm4lite.py pieces`. Built against llama.cpp's
// src/unicode.cpp and src/unicode-data.cpp: results/glm47-flash.md has the line.
#include "unicode.h"
#include <cstdio>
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
int main() {
    std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    size_t at = 0;
    while (at < all.size()) {
        size_t end = all.find('\0', at);
        if (end == std::string::npos) end = all.size();
        std::string text = all.substr(at, end - at);
        at = end + 1;
        auto cpts = unicode_cpts_from_utf8(text);
        auto lens = unicode_split_llama3(cpts, {cpts.size()});
        printf("{\"text\": "); quote(text); printf(", \"pieces\": [");
        size_t p = 0;
        for (size_t i = 0; i < lens.size(); i++) {
            std::string piece;
            for (size_t k = 0; k < lens[i]; k++) unicode_cpt_to_utf8(cpts[p + k], piece);
            p += lens[i];
            printf("%s%zu", i ? ", " : "", piece.size());
        }
        printf("]}\n");
    }
}
