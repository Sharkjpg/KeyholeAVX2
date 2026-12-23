"""The tekken pre-tokenizers (NemoChonk-Nano's tokenizer.ggml.pre, `tekken` or `tekken-num3`) against llama.cpp's.

  python -I lab/tekken.py cats LLAMA_TEKKEN OUT.rs     the categories llama.cpp's regex reads, as a Rust table
                                                       (engine/src/tokenizer/tekken_cats.rs)
  python -I lab/tekken.py pieces LLAMA_TEKKEN OUT.json texts cut by both splits (engine/fixtures/tekken-pieces.json)
  python -I lab/tekken.py vocab TEXTS_FROM OUT.gguf [tekken|tekken-num3]
                                                       a small tekken-style vocabulary (byte-level BPE, 1200 merges
                                                       learned from the texts), for llama-tokenize against the engine
  python -I lab/tekken.py tokens LLAMA_TOKENIZE MODEL.gguf OUT.bin
                                                       llama.cpp's tokens of the texts, for `engine tokcheck`
  python -I lab/tekken.py texts OUT.txt                the texts, separated by 0 bytes

LLAMA_TEKKEN is lab/llama_tekken.cpp built against llama.cpp (results/nemochonk-nano.md has the line).
"""
import json
import os
import subprocess
import sys

LAB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB)

# Texts for what tekken tells apart and llama3's split does not: the case of letters (an upper run then a lower run),
# titlecase letters, marks before and inside words, digits grouped by three from the right, slashes after punctuation.
TEKKEN_TEXTS = [
    "HTTPServer XMLHttpRequest getHTTPResponseCode iOS macOS McDonald's ALLCAPS lowercase MiXeD CamelCase",
    "\u01c5ungla \u01c8ubljana \u01f2zemlja \u1f88\u1f89 Title\u01c5case",  # titlecase letters (Lt)
    "\u0301abc a\u0301b\u0302C\u0303D \u0928\u092e\u0938\u094d\u0924\u0947 \u0e40\u0e1b\u0e47\u0e19",  # marks
    "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 3.14159 2026-12-23 \u0661\u0662\u0663\u0664\u0665",
    "path/to/file.rs ../../up // comment /* block */ http://example.com/a/b?c=d&e=f !!/ ;;/\n/",
    "[INST] What is 2+2? [/INST] 4</s><s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]",
    "\u02b0\u02b2 \u3005\u3006 \u02bcapostrophe \u02bbokina",  # modifier letters (Lm)
    "\u00a0\u2009\u3000 \t\n\r\n \u0085\u2028\u2029 end",
]


def all_texts():
    import qwenfixture
    import glm4lite
    return TEKKEN_TEXTS + glm4lite.GLM_TEXTS + qwenfixture.TEXTS + qwenfixture.repo_chunks()[::4]


def cats(exe, out):
    printed = subprocess.run([exe, "cats"], capture_output=True, text=True, check=True).stdout.split("\n")
    # llama.cpp's bits: N 1, Lu 2, Ll 4, Lm/Lo 8, M 16, space 128, Lt 2048; the table's: N 1, Lu 2, Ll 4, Lo 8, M 16,
    # space 32, Lt 64.
    rows = []
    for line in printed:
        if not line:
            continue
        c, k = map(int, line.split())
        m = (k & 31) | (32 if k & 128 else 0) | (64 if k & 2048 else 0)
        if not rows or rows[-1][1] != m:
            rows.append((c, m))
    starts = ", ".join(f"0x{c:05X}" for c, _ in rows)
    bits = ", ".join(str(m) for _, m in rows)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("//! The categories llama.cpp's regexes read of every code point (llama_vocab_regex_dsl::cats_from_cpt, from its\n"
                "//! table of Unicode 15.1), for the pre-tokenizers `tekken` and `tekken-num3`: a code point has the bits of the last\n"
                "//! start at or below it. Written by `python -I lab/tekken.py cats`.\n\n"
                f"pub(super) const STARTS: [u32; {len(rows)}] = [{starts}];\n"
                "/// N 1, Lu 2, Ll 4, Lm and Lo 8 (llama.cpp does not tell them apart), M 16, White_Space 32, Lt 64.\n"
                f"pub(super) const BITS: [u8; {len(rows)}] = [{bits}];\n")
    print(f"{len(rows)} ranges into {out}")


def pieces(exe, out):
    texts = all_texts()
    data = b"\0".join(t.encode("utf-8") for t in texts)
    got = {}
    for pre in ("tekken", "tekken-num3"):
        printed = subprocess.run([exe, "split", pre], input=data, capture_output=True, check=True).stdout.decode("utf-8")
        rows = [json.loads(line) for line in printed.split("\n") if line.startswith("{")]  # not splitlines: U+2028 is in texts
        assert len(rows) == len(texts), (len(rows), len(texts))
        got[pre] = [r["pieces"] for r in rows]
    rows = [json.dumps({"text": t, "tekken": a, "num3": b}, ensure_ascii=False) for t, a, b in zip(texts, got["tekken"], got["tekken-num3"])]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(rows) + "\n]\n")
    differ = sum(a != b for a, b in zip(got["tekken"], got["tekken-num3"]))
    print(f"{len(texts)} texts cut by llama.cpp's tekken and tekken-num3 splits into {out} ({differ} cut otherwise by the two)")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def vocab(texts_from, out, pre):
    """Byte-level BPE learned greedily (most frequent pair first, ties to the first seen) over the texts' tekken pieces,
    llama.cpp's pieces read from texts_from (the fixture): the vocabulary, its merges and Mistral's control tokens."""
    import numpy as np  # noqa: F401  (gguf needs it)
    sys.path.insert(0, os.environ.get("GGUF_PY", "/home/claude/upstream/llama.cpp/gguf-py"))
    import gguf
    enc = bytes_to_unicode()
    rows = json.load(open(texts_from, encoding="utf-8"))
    words = {}
    for r in rows:
        b = r["text"].encode("utf-8")
        at = 0
        for n in r["num3" if pre == "tekken-num3" else "tekken"]:
            w = tuple(enc[x] for x in b[at:at + n])
            words[w] = words.get(w, 0) + 1
            at += n
    specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
                "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]",
                "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]", "[THINK]", "[/THINK]"]
    tokens = specials + [enc[b] for b in range(256)]
    merges = []
    seen = set(tokens)
    for _ in range(1200):
        counts = {}
        for w, n in words.items():
            for a, b in zip(w, w[1:]):
                counts[(a, b)] = counts.get((a, b), 0) + n
        if not counts:
            break
        (a, b), _n = max(counts.items(), key=lambda kv: kv[1])
        merges.append(f"{a} {b}")
        if a + b not in seen:
            tokens.append(a + b)
            seen.add(a + b)
        new = {}
        for w, n in words.items():
            out_w, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out_w.append(a + b)
                    i += 2
                else:
                    out_w.append(w[i])
                    i += 1
            new[tuple(out_w)] = new.get(tuple(out_w), 0) + n
        words = new
    w = gguf.GGUFWriter(out, "llama")
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(tokens)
    w.add_token_types([3] * len(specials) + [1] * (len(tokens) - len(specials)))
    w.add_token_merges(merges)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_block_count(1)
    w.add_context_length(4096)
    w.add_embedding_length(64)
    w.add_feed_forward_length(64)
    w.add_head_count(1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{len(tokens)} tokens, {len(merges)} merges, pre-tokenizer {pre}: {out}")


def tokens(tool, model, out):
    """llama.cpp's tokens of every text (llama-tokenize, no BOS), as a file of sequences for `engine tokcheck`."""
    import tempfile
    import qwenfixture
    decode = qwenfixture.decoder(model)
    seqs = []
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "text.txt")
        for t in all_texts():
            with open(f, "wb") as fh:
                fh.write(t.encode("utf-8"))
            printed = subprocess.run([tool, "-m", model, "-f", f, "--ids", "--no-bos", "--no-escape", "--log-disable"],
                                     capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
            seqs.append(json.loads([line for line in printed.splitlines() if line.startswith("[")][-1]))
            assert decode(seqs[-1]) == t.encode("utf-8"), f"llama.cpp's tokens do not decode to the text: {t[:80]!r}"
    qwenfixture.write_sequences(out, seqs)
    print(f"{len(seqs)} texts -> {sum(map(len, seqs))} tokens in {out}; each decodes to its text")


def texts(out):
    with open(out, "wb") as f:
        f.write(b"\0".join(t.encode("utf-8") for t in all_texts()))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"cats": cats, "pieces": pieces, "vocab": vocab, "tokens": tokens, "texts": texts}[cmd](*args)
