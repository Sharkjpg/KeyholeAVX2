"""Run the lab's chat prompts (prompts.json) through a running llama.cpp server.

Gives two things: the baseline's speed on this PC, and the token sequences (the formatted
prompt plus what the model wrote). `post` is the lab's request to a server (lab/tasks.py).

    llama-server -m MODEL.gguf --port 8090 ...
    python lab/chat.py http://127.0.0.1:8090 OUT.json [N]    # token lists -> OUT.json, speeds -> stdout; first N prompts only
"""
import json
import sys
import urllib.request
from pathlib import Path

REPLY_TOKENS = 400


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.load(response)


def main(server, out_path, n_prompts=None):
    prompts = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf-8"))[: n_prompts and int(n_prompts)]
    sequences, made, seconds = [], 0, 0.0
    for i, prompt in enumerate(prompts):
        text = post(server + "/apply-template", {"messages": [{"role": "user", "content": prompt}]})["prompt"]
        ids = post(server + "/tokenize", {"content": text, "parse_special": True})["tokens"]
        # The model card's sampling settings; a fixed seed so a rerun on the same build repeats.
        reply = post(server + "/completion", {"prompt": ids, "n_predict": REPLY_TOKENS, "temperature": 1.0, "top_p": 1.0,
                                              "seed": 42, "return_tokens": True, "cache_prompt": False})
        t = reply["timings"]
        assert len(reply["tokens"]) == t["predicted_n"], "the server did not return the reply's tokens"
        sequences.append(ids + reply["tokens"])
        made += t["predicted_n"]
        seconds += t["predicted_ms"] / 1000
        print(f"prompt {i + 1:2}: {t['prompt_n']:4} tokens in at {t['prompt_per_second']:7.1f} tok/s, "
              f"{t['predicted_n']:4} out at {t['predicted_per_second']:7.2f} tok/s", flush=True)
        Path(out_path).write_text(json.dumps(sequences))  # after every prompt: a stopped run keeps what it has
    print(f"generation: {made} tokens in {seconds:.1f} s = {made / seconds:.2f} tok/s over {len(prompts)} prompts")


if __name__ == "__main__":
    main(*sys.argv[1:])
