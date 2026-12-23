// llama.cpp's server's rendering of chat requests (common_chat_templates_apply, as tools/server renders them), for
// `python -I lab/chatcases.py`: argv[1] a template file, argv[2] its BOS text, argv[3] its EOS text; stdin a JSON array of
// requests {"messages", "tools"?, "add_generation_prompt"?, "enable_thinking"?, "kwargs"?}; stdout one JSON line a
// request, {"parts": [[text, 0 template or 1 the request's own text], ...]} or {"error": ...}; with argv[4] a model file,
// also "tokens", the prompt's tokens as the server makes them of the parts (tokenize_chat_prompt: BOS where the
// vocabulary adds one, each part alone, special tokens parsed in the template's parts only). Built against
// llama.cpp's libllama-common: results/nemochonk-nano.md has the line.
#include "chat.h"
#include "common.h"
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: llama_chat TEMPLATE BOS EOS < requests.json\n"); return 2; }
    std::ifstream f(argv[1]);
    std::stringstream ss; ss << f.rdbuf();
    llama_model * model = nullptr;
    if (argc >= 5) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(argv[4], mp);
        if (!model) { fprintf(stderr, "cannot load %s\n", argv[4]); return 1; }
    }
    // With a model, BOS is stripped from the template's text where the vocabulary adds it, as the server's init does.
    auto tmpls = common_chat_templates_init(model, ss.str(), argv[2], argv[3]);
    std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    auto reqs = common_json::parse(all);
    for (size_t i = 0; i < reqs.size(); i++) {
        const auto & r = reqs[i];
        try {
            common_chat_templates_inputs in;
            in.messages = common_chat_msgs_parse_oaicompat(r.at("messages"));
            if (r.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(r.at("tools"));
            if (r.contains("add_generation_prompt")) in.add_generation_prompt = r.at("add_generation_prompt").get<bool>();
            if (r.contains("enable_thinking")) in.enable_thinking = r.at("enable_thinking").get<bool>();
            if (r.contains("kwargs")) for (const auto & [k, v] : r.at("kwargs").items()) in.chat_template_kwargs[k] = v.dump();
            auto p = common_chat_templates_apply(tmpls.get(), in);
            common_json out = common_json::array();
            for (const auto & part : p.prompt.parts) {
                common_json one = common_json::array();
                one.push_back(part.text);
                one.push_back(part.is_input() ? 1 : 0);
                out.push_back(one);
            }
            common_json row = common_json::object();
            row["parts"] = out;
            if (model) {
                const llama_vocab * vocab = llama_model_get_vocab(model);
                common_json toks = common_json::array();
                if (llama_vocab_get_add_bos(vocab)) toks.push_back(llama_vocab_bos(vocab));
                for (const auto & part : p.prompt.parts)
                    for (auto t : common_tokenize(vocab, part.text, false, !part.is_input())) toks.push_back(t);
                if (llama_vocab_get_add_eos(vocab)) toks.push_back(llama_vocab_eos(vocab));
                row["tokens"] = toks;
            }
            printf("%s\n", row.dump().c_str());
        } catch (const std::exception & e) {
            common_json row = common_json::object();
            row["error"] = std::string(e.what());
            printf("%s\n", row.dump().c_str());
        }
    }
}
