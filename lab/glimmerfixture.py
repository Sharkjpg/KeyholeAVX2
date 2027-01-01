"""Muse Glimmer's chat format as its own template writes it: the reference of the engine's renderer (engine/src/muse/template.rs).

    python -I lab/glimmerfixture.py MODEL.gguf|TEMPLATE.jinja REQUESTS.json

REQUESTS.json is a list of requests as chat completions takes them (engine/fixtures/glimmer-requests.json), each with a name. The template of
the model's file (`tokenizer.chat_template`), or the text of TEMPLATE.jinja, renders each in Jinja2, as transformers does (`raise_exception`,
`tojson` as Python's json writes it), and the text goes into the request's `prompt`. The day is 2026-12-30, and a request that names no effort
is rendered at `high`, the server's default. The engine's tests compare what the engine makes of the same requests.

The template writes one `<|patch|>` for a picture. The model reads as many as the picture has tokens, between `<|image_start|>` and `<|image_end|>`,
as llama.cpp gives them to it (tools/mtmd/mtmd.cpp), and so the text has them here: by the picture's size (lab/glimmer_vision.py, `target`).

Needs Jinja2 (3.1.6 when this was written).
"""
import base64
import json
import re
import struct
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))  # run with -I, which leaves the script's own directory out

from gguf_bytes import header  # noqa: E402

DAY = "2026-12-30"


def tokens(messages):
    """The tokens of each picture of a request, in order: PNGs in `data:` URLs."""
    from glimmer_vision import CAP, target
    for m in messages:
        for part in m["content"] if isinstance(m.get("content"), list) else []:
            if part["type"] == "image_url":
                size = base64.b64decode(part["image_url"]["url"].split(";base64,")[1])[16:24]  # of the header, right behind the file's mark
                nx, ny = target(*struct.unpack(">II", size), CAP)
                yield nx * ny


def main(source, requests):
    import jinja2

    def refused(why):
        raise ValueError(why)

    if source.endswith(".gguf"):
        text = header(source)[0]["tokenizer.chat_template"]
    else:
        text = Path(source).read_text(encoding="utf-8")
    text = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", text)  # transformers' own tag, which marks the model's words for training
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = refused
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    template = env.from_string(text)
    path = Path(requests)
    bodies = json.loads(path.read_text(encoding="utf-8"))
    for body in bodies:
        messages = json.loads(json.dumps(body["messages"]))
        for m in messages:
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        given = {k: body[k] for k in ("tools", "response_format") if k in body}
        said = template.render(messages=messages, bos_token="<|begin_of_text|>", current_date=DAY, add_generation_prompt=True, reasoning_effort=body.get("reasoning_effort", "high"), **given)
        first, *rest = said.split("<|patch|>")  # which no text can spell: the template breaks a caller's "<|"
        counts = list(tokens(messages))
        assert len(counts) == len(rest), f"{body['name']}: {len(counts)} pictures, and {len(rest)} in its text"
        body["prompt"] = first + "".join("<|image_start|>" + "<|patch|>" * n + "<|image_end|>" + text for n, text in zip(counts, rest))
    path.write_text(json.dumps(bodies, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(bodies)} requests rendered, {sum(len(b['prompt']) for b in bodies)} characters")


if __name__ == "__main__":
    main(*sys.argv[1:3])
