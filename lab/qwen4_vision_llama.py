"""llama.cpp b12675's own answers about an image, for lab/qwen4_vision.py to be checked against.

It drives the llama.cpp build in tools/llama.cpp/b12675-vulkan, the one downloaded program the lab
runs: its mtmd.dll through ctypes for an image's embeddings and a prompt's tokens and positions,
and its llama-server.exe for the big model's probabilities on an image prompt. llama.cpp reads the
PNG itself (stb_image), as its server does. The C structures below are copied from the headers of
the same version (src-b12675: include/llama.h, tools/mtmd/mtmd.h, mtmd-helper.h) and checked
against the libraries' own defaults before use. numpy only: torch's OpenMP and llama.cpp's must
not meet in one process.

    python -I lab/qwen4_vision_llama.py embd PNG OUT.npy [--cpu] [--mmproj MMPROJ --model MODEL]   # the image's embeddings, by llama.cpp's projector code
    python -I lab/qwen4_vision_llama.py serve PNG PROMPT.txt N OUT.json [--cpu] [--mmproj MMPROJ --model MODEL]   # llama-server: N tokens, greedy, ten probabilities each
    python -I lab/qwen4_vision_llama.py pass PNG PROMPT.txt SERVER.json EMB.npy OUT.json [--mmproj MMPROJ --model MODEL]   # tokens and M-RoPE positions for a pass
    python -I lab/qwen4_vision_llama.py cut MMPROJ MODEL PROMPTS.json OUT.bin           # rendered prompts with pictures, cut into tokens as mtmd cuts them

PROMPT.txt is the prompt as the model reads it, chat template applied, with <__media__> where the
image goes; llama.cpp puts <|vision_start|>, the image's tokens and <|vision_end|> there. Without
--mmproj and --model, `embd` reads Qwen3.8-Flash-Next's projector with its vocabulary; MODEL is the
text model whose vocabulary (and width, which the projector's must equal) llama.cpp takes. `cut`
takes a list of {"text": PROMPT, "pictures": [BASE64, ...]} (lab/qwenfixture.py `pictures` writes
it) and writes each prompt's tokens as the engine's sequence files hold them, every token of a
picture as <|image_pad|> (248056), the placeholder the engine's prompt holds there.
"""
import base64
import ctypes as C
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header  # noqa: E402

MAIN =os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))  # a worktree's main checkout
if not os.path.isdir(os.path.join(MAIN, "tools", "llama.cpp")):
    MAIN = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # run from the main checkout itself
LLAMA = os.path.join(MAIN, "tools", "llama.cpp", "b12675-vulkan")
MODELS = os.path.join(MAIN, "models", "Qwen3.8-Flash-Next-GGUF")
MODEL = os.path.join(MODELS, "Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf")
MMPROJ = os.path.join(MODELS, "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf")
IMAGE_TOKEN = 248056  # the placeholder of an image position, in the n-gram hash too (qwen4exp.ple.image_token_id)


class ModelParams(C.Structure):  # llama.h llama_model_params
    _fields_ = [("devices", C.c_void_p), ("tensor_buft_overrides", C.c_void_p), ("n_gpu_layers", C.c_int32), ("split_mode", C.c_int),
                ("load_mode", C.c_int), ("lazy_mode", C.c_int), ("main_gpu", C.c_int32), ("tensor_split", C.c_void_p),
                ("progress_callback", C.c_void_p), ("progress_callback_user_data", C.c_void_p), ("kv_overrides", C.c_void_p),
                ("vocab_only", C.c_bool), ("check_tensors", C.c_bool), ("use_extra_bufts", C.c_bool), ("no_host", C.c_bool),
                ("no_alloc", C.c_bool), ("load_mtp", C.c_bool)]


class MtmdParams(C.Structure):  # mtmd.h mtmd_context_params
    _fields_ = [("use_gpu", C.c_bool), ("device", C.c_void_p), ("print_timings", C.c_bool), ("n_threads", C.c_int),
                ("image_marker", C.c_char_p), ("media_marker", C.c_char_p), ("flash_attn_type", C.c_int), ("warmup", C.c_bool),
                ("image_min_tokens", C.c_int), ("image_max_tokens", C.c_int), ("cb_eval", C.c_void_p), ("cb_eval_user_data", C.c_void_p),
                ("batch_max_tokens", C.c_int32), ("progress_callback", C.c_void_p), ("progress_callback_user_data", C.c_void_p)]


class VideoParams(C.Structure):  # mtmd-helper.h mtmd_helper_video_init_params
    _fields_ = [("fps_target", C.c_float), ("ffmpeg_bin_dir", C.c_char_p), ("timestamp_interval_ms", C.c_int64),
                ("no_soundtrack", C.c_bool), ("decoder", C.c_void_p)]


class InitOpt(C.Structure):  # mtmd-helper.h mtmd_helper_init_opt
    _fields_ = [("video_params", VideoParams)]


class BitmapWrapper(C.Structure):  # mtmd-helper.h mtmd_helper_bitmap_wrapper
    _fields_ = [("bitmap", C.c_void_p), ("video_ctx", C.c_void_p)]


class InputText(C.Structure):  # mtmd.h mtmd_input_text
    _fields_ = [("text", C.c_char_p), ("text_len", C.c_size_t), ("add_special", C.c_bool), ("parse_special", C.c_bool)]


class DecoderPos(C.Structure):  # mtmd.h mtmd_decoder_pos
    _fields_ = [("t", C.c_uint32), ("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]


def libs():
    os.add_dll_directory(LLAMA)
    ggml, llama, mtmd = (C.CDLL(os.path.join(LLAMA, n)) for n in ("ggml.dll", "llama.dll", "mtmd.dll"))
    ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
    llama.llama_model_default_params.restype = ModelParams
    llama.llama_model_load_from_file.argtypes, llama.llama_model_load_from_file.restype = [C.c_char_p, ModelParams], C.c_void_p
    mtmd.mtmd_context_params_default.restype = MtmdParams
    mtmd.mtmd_init_from_file.argtypes, mtmd.mtmd_init_from_file.restype = [C.c_char_p, C.c_void_p, MtmdParams], C.c_void_p
    mtmd.mtmd_helper_init_opt_default.restype = InitOpt
    mtmd.mtmd_helper_bitmap_init_from_file.argtypes = [C.c_void_p, C.c_char_p, C.c_bool, InitOpt]
    mtmd.mtmd_helper_bitmap_init_from_file.restype = BitmapWrapper
    mtmd.mtmd_helper_bitmap_init_from_buf.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_bool, InitOpt]
    mtmd.mtmd_helper_bitmap_init_from_buf.restype = BitmapWrapper
    mtmd.mtmd_bitmap_init.argtypes, mtmd.mtmd_bitmap_init.restype = [C.c_uint32, C.c_uint32, C.c_char_p], C.c_void_p
    mtmd.mtmd_input_chunks_init.restype = C.c_void_p
    mtmd.mtmd_tokenize.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(InputText), C.POINTER(C.c_void_p), C.c_size_t]
    mtmd.mtmd_input_chunks_size.argtypes, mtmd.mtmd_input_chunks_size.restype = [C.c_void_p], C.c_size_t
    mtmd.mtmd_input_chunks_get.argtypes, mtmd.mtmd_input_chunks_get.restype = [C.c_void_p, C.c_size_t], C.c_void_p
    mtmd.mtmd_input_chunk_get_type.argtypes = [C.c_void_p]
    mtmd.mtmd_input_chunk_get_tokens_text.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
    mtmd.mtmd_input_chunk_get_tokens_text.restype = C.POINTER(C.c_int32)
    mtmd.mtmd_input_chunk_get_n_tokens.argtypes, mtmd.mtmd_input_chunk_get_n_tokens.restype = [C.c_void_p], C.c_size_t
    mtmd.mtmd_input_chunk_get_n_pos.argtypes, mtmd.mtmd_input_chunk_get_n_pos.restype = [C.c_void_p], C.c_int32
    mtmd.mtmd_input_chunk_get_tokens_image.argtypes, mtmd.mtmd_input_chunk_get_tokens_image.restype = [C.c_void_p], C.c_void_p
    mtmd.mtmd_image_tokens_get_decoder_pos.argtypes = [C.c_void_p, C.c_int32, C.c_size_t]
    mtmd.mtmd_image_tokens_get_decoder_pos.restype = DecoderPos
    mtmd.mtmd_encode_chunk.argtypes = [C.c_void_p, C.c_void_p]
    mtmd.mtmd_get_output_embd.argtypes, mtmd.mtmd_get_output_embd.restype = [C.c_void_p], C.POINTER(C.c_float)
    mtmd.mtmd_decode_use_mrope.argtypes, mtmd.mtmd_decode_use_mrope.restype = [C.c_void_p], C.c_bool
    ggml.ggml_backend_load_all_from_path(LLAMA.encode())
    return llama, mtmd


def context(cpu, mmproj=MMPROJ, model_path=MODEL, **others):
    """The projector on the GPU (Vulkan) or the CPU, with the text model's vocabulary only (no weights; for
    Flash-Next its shard 1). `others`: more of mtmd_context_params."""
    llama, mtmd = libs()
    mp = llama.llama_model_default_params()
    assert (mp.n_gpu_layers, mp.split_mode, mp.use_extra_bufts, mp.vocab_only, mp.load_mtp) == (-1, 1, True, False, False), "llama_model_params layout"
    mp.vocab_only = True
    model = llama.llama_model_load_from_file(model_path.encode(), mp)
    assert model, "the vocabulary did not load"
    p = mtmd.mtmd_context_params_default()
    assert (p.use_gpu, p.n_threads, p.media_marker, p.image_min_tokens, p.batch_max_tokens) == (True, 4, b"<__media__>", -1, 1024), "mtmd_context_params layout"
    p.use_gpu, p.n_threads, p.warmup, p.print_timings = not cpu, 8, False, True
    for name, value in others.items():
        setattr(p, name, value)
    ctx = mtmd.mtmd_init_from_file(mmproj.encode(), model, p)
    assert ctx, "the projector did not load"
    return mtmd, ctx


def bitmap(mtmd, ctx, picture):
    """A picture for mtmd, read by llama.cpp's own loader: from a file, or from its bytes; or its pixels, uint8 [H, W, 3]."""
    if isinstance(picture, np.ndarray):
        return mtmd.mtmd_bitmap_init(picture.shape[1], picture.shape[0], picture.tobytes())
    opt = mtmd.mtmd_helper_init_opt_default()
    assert (opt.video_params.fps_target, opt.video_params.timestamp_interval_ms) == (4.0, 5000), "mtmd_helper_init_opt layout"
    if isinstance(picture, bytes):
        bmp = mtmd.mtmd_helper_bitmap_init_from_buf(ctx, picture, len(picture), False, opt).bitmap
    else:
        bmp = mtmd.mtmd_helper_bitmap_init_from_file(ctx, picture.encode(), False, opt).bitmap
    assert bmp, f"llama.cpp could not read {picture if isinstance(picture, str) else 'a picture'}"
    return bmp


def chunks(mtmd, ctx, pictures, prompt):
    """The prompt cut as llama.cpp cuts it: [("text", tokens) | ("image", chunk pointer, n_tokens)]. `pictures`
    is one picture (a file's path) or a list of them (paths or bytes), in the order of the prompt's markers."""
    bmps = [bitmap(mtmd, ctx, p) for p in (pictures if isinstance(pictures, list) else [pictures])]
    text = prompt.encode()
    out = mtmd.mtmd_input_chunks_init()
    assert mtmd.mtmd_tokenize(ctx, out, InputText(text, len(text), True, True), (C.c_void_p * len(bmps))(*bmps), len(bmps)) == 0
    res = []
    for i in range(mtmd.mtmd_input_chunks_size(out)):
        ch = mtmd.mtmd_input_chunks_get(out, i)
        if mtmd.mtmd_input_chunk_get_type(ch) == 0:
            n = C.c_size_t()
            t = mtmd.mtmd_input_chunk_get_tokens_text(ch, C.byref(n))
            res.append(("text", [t[j] for j in range(n.value)]))
        else:
            res.append(("image", ch, mtmd.mtmd_input_chunk_get_n_tokens(ch)))
    return res


def option(opts, name, default):
    return opts[opts.index(name) + 1] if name in opts else default


def embd(png, out, *opts):
    mmproj = option(opts, "--mmproj", MMPROJ)
    width = header(mmproj)[0]["clip.vision.projection_dim"]  # the rows' width: the text model's
    mtmd, ctx = context("--cpu" in opts, mmproj, option(opts, "--model", MODEL))
    (_, ch, n), = [c for c in chunks(mtmd, ctx, png, "<__media__>") if c[0] == "image"]
    took = []
    for _ in range(2):  # the first encode also builds the graph (and on the GPU compiles its pipelines)
        t0 = time.time()
        assert mtmd.mtmd_encode_chunk(ctx, ch) == 0
        took.append(time.time() - t0)
    e = np.ctypeslib.as_array(mtmd.mtmd_get_output_embd(ctx), shape=(n * width,)).reshape(n, width).copy()
    np.save(out, e)
    print(f"{png}: llama.cpp on the {'CPU' if '--cpu' in opts else 'GPU'}: {n} tokens in {took[0]:.2f} s, again in {took[1]:.2f} s -> {out}")


def serve(png, prompt_txt, n, out, *opts):
    """llama-server on the big model, as llama.cpp's own CPU and GPU runs of lab/qwen4-check.sh: N tokens,
    greedy, with the ten most likely tokens and their probabilities (before sampling) at each. --mmproj and
    --model name another model and its vision part. The server's working set is held to 12 GiB from its start
    (lab/qwenfixture.py `working_set`): it maps all of a model file larger than the PC's memory can spare."""
    from qwenfixture import WORKING_SET, working_set
    cpu = "--cpu" in opts
    flags = ["-ngl", "0", "-dev", "none", "-fa", "off", "-ctk", "f32", "-ctv", "f32", "--no-mmproj-offload"] if cpu else ["-ngl", "99", "--cpu-moe"]
    log = open(os.path.splitext(out)[0] + ".log", "w")
    port = 8093
    srv = subprocess.Popen([os.path.join(LLAMA, "llama-server.exe"), "-m", option(opts, "--model", MODEL), "--mmproj", option(opts, "--mmproj", MMPROJ), "-c", "2048", "-t", "8", "-nr", "-fit", "off",
                            "--no-warmup", "-np", "1", "--host", "127.0.0.1", "--port", str(port), *flags], stdout=log, stderr=subprocess.STDOUT)
    try:
        assert working_set(srv.pid, WORKING_SET), f"the server's working set could not be held to {WORKING_SET} GiB: not run"
        t0 = time.time()
        while True:
            assert srv.poll() is None, f"llama-server stopped, see {log.name}"
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(1)
        loaded = time.time() - t0
        marker = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/props"))["media_marker"]  # the server draws its own marker
        prompt = open(prompt_txt, encoding="utf-8").read().replace("<__media__>", marker)
        body = {"prompt": {"prompt_string": prompt, "multimodal_data": [base64.b64encode(open(png, "rb").read()).decode()]},
                "n_predict": int(n), "temperature": 0.0, "n_probs": 10, "post_sampling_probs": False, "cache_prompt": False, "return_tokens": True}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req, timeout=600))
        res["loaded_s"] = loaded
        json.dump(res, open(out, "w"), indent=1)
        print(f"loaded in {loaded:.0f} s; prompt {res['timings']['prompt_n']} tokens in {res['timings']['prompt_ms'] / 1e3:.1f} s, "
              f"{res['timings']['predicted_n']} written at {res['timings']['predicted_per_second']:.2f} tok/s: {res['content']!r} -> {out}")
    finally:
        srv.terminate()
        srv.wait(30)


def pass_spec(png, prompt_txt, server_json, emb, out, *opts):
    """The tokens of the prompt and of the reply (all but its last token) with llama.cpp's M-RoPE positions,
    for lab/qwen4.py run: a text token at p is (p, p, p); image
    token i of a grid nx wide is (p0, p0 + i // nx, p0 + i % nx), and the text after the image starts at
    p0 + max(nx, ny)."""
    mtmd, ctx = context(True, option(opts, "--mmproj", MMPROJ), option(opts, "--model", MODEL))
    assert mtmd.mtmd_decode_use_mrope(ctx), "a model whose pictures have rotary positions of their own"
    srv = json.load(open(server_json))
    tokens, positions, p = [], [], 0
    for c in chunks(mtmd, ctx, png, open(prompt_txt, encoding="utf-8").read()):
        if c[0] == "text":
            tokens += c[1]
            positions += [[p + i] * 3 for i in range(len(c[1]))]
            p += len(c[1])
        else:
            img = mtmd.mtmd_input_chunk_get_tokens_image(c[1])
            for i in range(c[2]):
                d = mtmd.mtmd_image_tokens_get_decoder_pos(img, p, i)
                positions.append([d.t, d.y, d.x])
            tokens += [IMAGE_TOKEN] * c[2]
            p += mtmd.mtmd_input_chunk_get_n_pos(c[1])
    n_prompt = len(tokens)
    assert srv["timings"]["prompt_n"] == n_prompt, f"llama-server read {srv['timings']['prompt_n']} prompt tokens, mtmd cut {n_prompt}"
    reply = srv["tokens"][:-1]
    tokens += reply
    positions += [[p + i] * 3 for i in range(len(reply))]
    json.dump({"tokens": tokens, "positions": positions, "image": os.path.abspath(emb), "n_prompt": n_prompt}, open(out, "w"))
    print(f"{n_prompt} prompt tokens ({tokens.count(IMAGE_TOKEN)} of the image) and {len(reply)} of the reply -> {out}")


def cut(mmproj, model, prompts_json, out):
    """Each prompt of PROMPTS.json cut as llama.cpp's server cuts a prompt with pictures (`process_mtmd_prompt`:
    mtmd_tokenize, special tokens added and parsed): its text's tokens, and every token of a picture as
    IMAGE_TOKEN. The pictures are read by llama.cpp's loader from their bytes, as the server reads a request's."""
    mtmd, ctx = context(True, mmproj, model)
    seqs = []
    for i, p in enumerate(json.load(open(prompts_json, encoding="utf-8"))):
        tokens, grids = [], []
        for c in chunks(mtmd, ctx, [base64.b64decode(b) for b in p["pictures"]], p["text"]):
            tokens += c[1] if c[0] == "text" else [IMAGE_TOKEN] * c[2]
            grids += [c[2]] if c[0] == "image" else []
        seqs.append(tokens)
        print(f"prompt {i}: {len(tokens)} tokens, pictures of {grids} tokens")
    with open(out, "wb") as f:  # as the engine reads sequences: u32 count, then per sequence u32 length and its tokens
        f.write(struct.pack("<I", len(seqs)) + b"".join(struct.pack(f"<I{len(s)}I", len(s), *s) for s in seqs))
    print(f"{len(seqs)} prompts cut -> {out}")


if __name__ == "__main__":
    {"embd": embd, "serve": serve, "pass": pass_spec, "cut": cut}[sys.argv[1]](*sys.argv[2:])
