// Run token ids through llama.cpp (CPU) and write every position's logits as f32, row after row (lab/glm_tiny.py's
// models and the real files alike). Build against a llama.cpp tree: results/glm47-flash.md has the line.
//   llama_logits MODEL.gguf TOKENS.bin OUT.bin [batch]     (TOKENS.bin: u32 ids; KV16=1 keeps llama.cpp's f16 KV cache)
// batch = how many positions go to one llama_decode (default all); 1 runs them one at a time.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <thread>
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: dump_logits MODEL TOKENS OUT [batch]\n"); return 2; }
    FILE * f = fopen(argv[2], "rb"); std::vector<llama_token> toks; unsigned u;
    while (fread(&u, 4, 1, f) == 1) toks.push_back((llama_token) u);
    fclose(f);
    int nb = argc > 4 ? atoi(argv[4]) : (int) toks.size();
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    auto cp = llama_context_default_params();
    nb = std::min(nb, 2048);
    cp.n_ctx = (uint32_t) std::max<size_t>(toks.size() + 16, 256); cp.n_batch = nb; cp.n_ubatch = nb;
    cp.n_threads = cp.n_threads_batch = (int) std::max(1u, std::thread::hardware_concurrency());
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (getenv("KV16") == nullptr) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[3], "wb");
    for (size_t at = 0; at < toks.size(); at += nb) {
        int n = (int) std::min<size_t>(nb, toks.size() - at);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) { b.token[i] = toks[at + i]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = n;
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, out);
        llama_batch_free(b);
    }
    fclose(out);
    fprintf(stderr, "%zu positions, %d logits each\n", toks.size(), nv);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
}
