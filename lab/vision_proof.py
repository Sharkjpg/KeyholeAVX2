"""A picture in a Messages request reaches the model: the proof from end to end, without Claude Code.

    python -I lab/vision_proof.py ENGINE.exe MODEL WARM MMPROJ SMALL.png QUESTION [LARGE.png QUESTION] [-- SERVER FLAGS]   # one rig job

Starts `engine serve --vision MMPROJ` and sends what Claude Code sends after a Read of a picture file (recorded
with lab/client.py: the tool's result is one image block, the file's own bytes in base64), with the Read tool
declared, temperature 0 and thinking off:

  1. the question, the model's call of Read, SMALL.png as its result: the model's answer;
  2. the same conversation with that answer and "Which word of it is a day of the week?": what the context kept
     of a prompt that holds a picture (all of it; the picture is not encoded again);
  3. with LARGE.png, a picture larger than the server's cap: the same shape, another conversation;
  4. that conversation with a line of text after the picture (SECOND QUESTION, about its lower part): the
     prompt leaves the context behind the picture, and the model goes back to a checkpoint inside it, where
     a piece of the prompt ended (the server's line says how much was kept);
  5. LARGE.png as many times as do not fit the context: refused in the API's words, on which Claude Code
     shortens the conversation;
  6. ten pictures of one colour each, pasted by the user, a new one a request: the vision part is read and let
     go ten times, and the server's lines say the VRAM in use before each (after ten as after one: nothing of
     a picture stays in VRAM).

    ... LARGE.png QUESTION "SECOND QUESTION" -- --ctx 4096 --ram-gb 24

Prints each answer with its usage and seconds, then the server's lines about pictures and its lines of record.
"""
import base64
import http.client
import json
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's own directory out
from session import PORT, start

READ = {"name": "Read", "description": "Reads a file from the local filesystem. A picture file is returned as the picture.",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}


def after_read(picture, question):
    """The messages after a Read of `picture`, as Claude Code sends them."""
    path = Path(picture)
    kind = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    image = {"type": "image", "source": {"type": "base64", "media_type": kind, "data": base64.b64encode(path.read_bytes()).decode()}}
    return [{"role": "user", "content": f"{question} It is in {path.name}."},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1_0", "name": "Read", "input": {"file_path": path.name}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": [image]}]}]


def plain(i):
    """A picture of our own as a PNG: 320 x 320 (100 tokens) of one colour, which follows `i`."""
    row = b"\x00" + bytes(((70 * i) % 256, (90 + 45 * i) % 256, (200 - 60 * i) % 256)) * 320
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 320, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 320)) + chunk(b"IEND", b"")


def ask(messages, limit=96):
    body = {"model": "keyhole", "max_tokens": limit, "temperature": 0, "thinking": {"type": "disabled"}, "tools": [READ], "messages": messages}
    conn, t0 = http.client.HTTPConnection("127.0.0.1", PORT, timeout=150), time.time()
    conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
    answer = json.loads(conn.getresponse().read())
    text = "".join(b.get("text", "") for b in answer.get("content", [])) or json.dumps(answer)
    print(f"  {time.time() - t0:.1f} s, usage {answer.get('usage')}, stop {answer.get('stop_reason')}\n  the model: {text!r}", flush=True)
    return text


def main(argv):
    flags = argv[argv.index("--") + 1:] if "--" in argv else []
    engine, model, warm, mmproj, *pictures = argv[:argv.index("--")] if "--" in argv else argv
    proc, log, load = start(engine, model, warm, ["--vision", mmproj, *flags])
    print(f"the server answers after {load:.1f} s", flush=True)
    try:
        small, question = pictures[:2]
        print(f"1. {question!r} with {Path(small).name}:")
        messages = after_read(small, question)
        said = ask(messages)
        print("2. the same, the answer, and a second question:")
        ask(messages + [{"role": "assistant", "content": [{"type": "text", "text": said}]}, {"role": "user", "content": "Which word of it is a day of the week?"}])
        if len(pictures) >= 5:
            print(f"3. {pictures[3]!r} with {Path(pictures[2]).name}:")
            messages = after_read(pictures[2], pictures[3])
            ask(messages)
            print(f"4. the same with a line after the picture, {pictures[4]!r}:")
            messages[2]["content"].append({"type": "text", "text": pictures[4]})
            ask(messages)
            print("5. the picture eight times:")
            messages[2]["content"][0]["content"] *= 8
            ask(messages)
            print("6. ten pictures of one colour, a new one a request:")
            for i in range(10):
                image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(plain(i)).decode()}}
                ask([{"role": "user", "content": [image, {"type": "text", "text": "Name this colour in one word."}]}], 4)
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("the server's lines:")
        print("".join(line for line in log if "picture" in line or "prompt tokens" in line or "refused" in line or "failed" in line), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
