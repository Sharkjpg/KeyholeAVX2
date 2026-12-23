// llama.cpp's server's rendering of chat requests (common_chat_templates_apply, as tools/server renders them), for
// `python -I lab/chatcases.py`: argv[1] a template file, argv[2] its BOS text, argv[3] its EOS text; stdin a JSON array of
// requests {"messages", "tools"?, "add_generation_prompt"?, "enable_thinking"?, "kwargs"?}; stdout one JSON line a
// request, {"parts": [[text, 0 template or 1 the request's own text], ...]} or {"error": ...}. Built against
// llama.cpp's libllama-common: results/nemochonk-nano.md has the line.
#include "chat.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: llama_chat TEMPLATE BOS EOS < requests.json\n"); return 2; }
    std::ifstream f(argv[1]);
    std::stringstream ss; ss << f.rdbuf();
    auto tmpls = common_chat_templates_init(nullptr, ss.str(), argv[2], argv[3]);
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
            printf("%s\n", row.dump().c_str());
        } catch (const std::exception & e) {
            common_json row = common_json::object();
            row["error"] = std::string(e.what());
            printf("%s\n", row.dump().c_str());
        }
    }
}
