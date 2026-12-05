"""Keyhole lab: score any weight-reading trick against exact inference on OLMoE-1B-7B.

The checkpoint is fp32 (27.7 GB) and fits in neither 32 GB RAM nor 16 GB VRAM, so weights
are held as fp16 (13.8 GB) and cast to fp32 where they are used; all math is fp32.
"Exact" here means that fp16-stored model running every expert the router picks.

Bytes of weights read per token are counted, not measured: every weight a token touches,
at the precision it is stored in.

This module is the harness. Tricks live in tricks.py; frontier.py runs the sweep.
"""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/OLMoE-1B-7B-0125"
EVAL = ROOT / "models/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
REF = ROOT / "results/cache/ref_logprobs.npy"  # exact next-token log-probs, every eval position
BLOCK = 32  # weights per quantization block
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)  # candidate scales, as a fraction of the block's absmax


def bpw(bits):
    """Stored bits per weight: fp16 as is, otherwise `bits` plus one fp16 scale per block."""
    return 16.0 if bits >= 16 else bits + 16 / BLOCK


def quantize(w, bits):
    """Round-to-nearest in blocks of 32 with one fp16 scale per block (the GGUF Q*_0 layout).

    Below 8 bits the scale is the candidate in CLIPS with the least squared error, so the
    control is not handicapped by plain absmax scaling. No calibration data is used.
    w: fp32 [..., n], n divisible by 32. Returns (int8 codes [..., n], fp16 scales [..., n/32]).
    """
    qmax = 2 ** (bits - 1) - 1
    blocks = w.reshape(-1, BLOCK)
    top = blocks.abs().amax(1, keepdim=True) / qmax
    codes = scales = err = None
    for clip in CLIPS if bits < 8 else CLIPS[:1]:
        s = (top * clip).half()
        s = torch.where(s == 0, torch.ones_like(s), s).float()  # an all-zero block keeps codes of 0
        q = torch.round(blocks / s).clamp_(-qmax - 1, qmax)
        e = (q * s - blocks).square().sum(1, keepdim=True)
        if codes is None:
            codes, scales, err = q, s, e
        else:
            better = e < err
            codes, scales, err = torch.where(better, q, codes), torch.where(better, s, scales), torch.minimum(e, err)
    return codes.to(torch.int8).reshape(w.shape), scales.half().reshape(*w.shape[:-1], -1)


def dequantize(codes, scales):
    """The fp32 weights that (codes, scales) stand for."""
    return (codes.reshape(*scales.shape, BLOCK).float() * scales.float().unsqueeze(-1)).reshape(codes.shape)


class Trick:
    """The plug-in interface. The base class is exact inference; override either hook."""

    name = "exact"

    def gate(self, layer, w):
        """Choose which routed experts run.

        w: [tokens, k] routing weights, largest first.
        Returns (keep [tokens, k] bool, weights [tokens, k] to mix the kept experts with).
        """
        return torch.ones_like(w, dtype=torch.bool), w

    def expert(self, lab, layer, e, x, rank):
        """Compute expert `e` of `layer` for the rows routed to it.

        x: [rows, hidden]; rank: [rows], the expert's position in each row's top-k (0 = top).
        Returns (output [rows, hidden], bytes of weights read for these rows in total).
        """
        return lab.mlp(layer, e, x)


class Lab:
    def __init__(self, device=None, batch=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Sequences per forward pass. One on GPU: VRAM is the tight resource (see set_bits).
        self.batch = batch or (1 if self.device == "cuda" else 8)
        self.trick = Trick()
        self.expert_bytes = self.expert_uses = 0
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().to(self.device)
        self.blocks = [layer.mlp for layer in self.model.model.layers]

        # fp16 storage, fp32 math: every weight goes through self.W where it is used. The
        # embedding table stays in RAM and the big lm_head is cast a slice at a time, both
        # to spare VRAM.
        emb = self.model.get_input_embeddings().to("cpu")
        emb.forward = lambda ids: F.embedding(ids.cpu(), emb.weight).float().to(self.device)
        linears = [m for m in self.model.modules() if isinstance(m, nn.Linear)]
        for m in linears:
            assert m.bias is None
            m.forward = lambda x, p=m.weight, rows=len(m.weight): torch.cat(
                [F.linear(x, self.W(p, slice(i, i + 8192))) for i in range(0, rows, 8192)], dim=-1
            )
        for li, block in enumerate(self.blocks):
            assert not block.gate.norm_topk_prob
            block.forward = lambda x, li=li: self.moe(li, x)

        # The two groups set_bits can quantize. Routers, norms and embeddings always stay at
        # 16 bits: they are 0.2% of the bytes a token reads.
        self.groups = {
            "experts": [p for b in self.blocks for p in b.experts.parameters()],
            "rest": [m.weight for m in linears],  # attention and lm_head
        }
        self.bits = {"experts": 16, "rest": 16}
        self.codes = {}  # id(parameter) -> (codes, scales) while it is stored below 16 bits
        self.pristine = {}  # id(parameter) -> its fp16 original, in RAM, to requantize from
        ex = self.blocks[0].experts
        self.expert_weights = ex.gate_up_proj[0].numel() + ex.down_proj[0].numel()
        self.rest_weights = sum(p.numel() for p in self.groups["rest"])
        quantizable = self.rest_weights + sum(p.numel() for p in self.groups["experts"])
        total = sum(p.numel() for p in self.model.parameters())
        # Read by every token at 16 bits: routers, norms, and one row of the embedding table.
        self.other_weights = total - quantizable - emb.weight.numel() + emb.weight.shape[1]

    def W(self, p, i=slice(None)):
        """fp32 weight, or index/slice `i` of its first dimension, from fp16 or from codes."""
        if id(p) in self.codes:
            codes, scales = self.codes[id(p)]
            return dequantize(codes[i], scales[i])
        return p[i].float()

    @torch.no_grad()
    def set_bits(self, bits, rest_bits=None):
        """Store the experts at `bits` and attention + lm_head at `rest_bits` (default: same).

        Below 16 bits a weight lives as int8 codes plus fp16 block scales and is dequantized
        at use. That is also what makes the sweep fast on this PC: at fp16 the model takes
        12.7 GiB, the desktop leaves about 13, and anything over spills into shared memory.
        """
        for group, want in (("experts", bits), ("rest", bits if rest_bits is None else rest_bits)):
            if want == self.bits[group]:
                continue
            for p in self.groups[group]:
                if id(p) not in self.pristine:  # first time away from 16 bits: p still holds the original
                    self.pristine[id(p)] = p.detach().cpu()
                src = self.pristine[id(p)]
                self.codes.pop(id(p), None)
                p.data = torch.empty(0, dtype=p.dtype, device=self.device)  # free before refilling
                if want >= 16:
                    p.data = src.to(self.device)
                    continue
                codes = torch.empty(src.shape, dtype=torch.int8, device=self.device)
                scales = torch.empty(*src.shape[:-1], src.shape[-1] // BLOCK, dtype=torch.float16, device=self.device)
                step = max(1, 2**23 // src[0].numel())  # slices of about 8M weights keep VRAM use flat
                for i in range(0, len(src), step):
                    codes[i : i + step], scales[i : i + step] = quantize(src[i : i + step].to(self.device).float(), want)
                self.codes[id(p)] = (codes, scales)
            self.bits[group] = want
        torch.cuda.empty_cache()

    def mlp(self, layer, e, x):
        """One expert, exactly as stored. Returns (output, bytes of weights read)."""
        ex = self.blocks[layer].experts
        gate, up = F.linear(x, self.W(ex.gate_up_proj, e)).chunk(2, dim=-1)
        y = F.linear(ex.act_fn(gate) * up, self.W(ex.down_proj, e))
        return y, len(x) * self.expert_weights * bpw(self.bits["experts"]) / 8

    def moe(self, layer, x):
        """The MoE block with the trick's hooks in it."""
        block = self.blocks[layer]
        h = x.reshape(-1, x.shape[-1])
        probs = F.softmax(F.linear(h, block.gate.weight.float()), dim=-1)
        w, idx = torch.topk(probs, block.gate.top_k, dim=-1)
        keep, w = self.trick.gate(layer, w)
        out = torch.zeros_like(h)
        for e in range(block.gate.num_experts):
            rows, rank = torch.where((idx == e) & keep)
            if len(rows):
                y, nbytes = self.trick.expert(self, layer, e, h[rows], rank)
                out.index_add_(0, rows, y * w[rows, rank, None])
                self.expert_bytes += nbytes
                self.expert_uses += len(rows)
        return out.reshape(x.shape)

    def fixed_bytes(self):
        """Bytes every token reads whatever the routing: attention and lm_head at their
        stored precision; routers, norms and one embedding row at 16 bits."""
        return self.rest_weights * bpw(self.bits["rest"]) / 8 + self.other_weights * 2

    def eval_ids(self, seqs=32, length=512):
        """The fixed eval set: the first seqs x length tokens of WikiText-2 test."""
        text = "\n\n".join(pq.read_table(EVAL).column("text").to_pylist())
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        return ids[: seqs * length].reshape(seqs, length)

    @torch.no_grad()
    def score(self, ids, trick=None, bits=16, rest_bits=None, reference=False):
        """Run `trick` over ids [seqs, length] with experts at `bits` and the rest at
        `rest_bits` (default: same), and compare with the stored exact run.

        With reference=True this run is the exact one: its log-probs are stored for later calls.
        """
        self.set_bits(bits, rest_bits)
        self.trick = trick or Trick()
        self.expert_bytes = self.expert_uses = 0
        seqs, length = ids.shape
        shape = (seqs, length - 1, self.model.config.vocab_size)
        if reference:
            REF.parent.mkdir(parents=True, exist_ok=True)
            ref = np.lib.format.open_memmap(REF, mode="w+", dtype=np.float32, shape=shape)
        else:
            ref = np.load(REF, mmap_mode="r")
            assert ref.shape == shape, "stored reference is for a different eval set; rerun the baseline"
        nll = kl = agree = 0.0
        for i in range(0, seqs, self.batch):
            batch = ids[i : i + self.batch].to(self.device)
            logits = self.model(batch, use_cache=False).logits
            for j in range(len(batch)):
                logp = F.log_softmax(logits[j, :-1].float(), dim=-1)  # position t predicts token t+1
                nll -= logp.gather(1, batch[j, 1:, None]).sum().item()
                if reference:
                    ref[i + j] = logp.cpu().numpy()
                else:
                    exact = torch.from_numpy(np.array(ref[i + j])).to(self.device)
                    agree += (exact.argmax(1) == logp.argmax(1)).sum().item()
                    logp = exact - logp  # log(p / q); in place from here on to spare VRAM
                    kl += exact.exp_().mul_(logp).sum(1).double().sum().item()
        if reference:
            ref.flush()
        scored = seqs * (length - 1)
        return {
            "trick": self.trick.name,
            "bits": self.bits["experts"],
            "rest_bits": self.bits["rest"],
            "tokens": ids.numel(),
            "bytes_per_token": self.fixed_bytes() + self.expert_bytes / ids.numel(),
            "expert_bytes_per_token": self.expert_bytes / ids.numel(),
            "experts_per_layer": self.expert_uses / ids.numel() / len(self.blocks),
            "kl": 0.0 if reference else kl / scored,
            "top1_agree": 1.0 if reference else agree / scored,
            "ppl": float(np.exp(nll / scored)),
        }

    @torch.no_grad()
    def selfcheck(self, ids):
        """Asserts that the harness computes what it claims to."""
        # Quantizer: error shrinks as bits grow, codes stay in range, and the scale search
        # never does worse than plain absmax.
        w = torch.randn(64, 128)
        errs = [(dequantize(*quantize(w, b)) - w).square().mean().item() for b in (2, 3, 4, 6, 8)]
        assert errs == sorted(errs, reverse=True) and errs[-1] < 1e-3, errs
        codes, scales = quantize(w, 4)
        assert codes.shape == w.shape and scales.shape == (64, 4) and -8 <= codes.min() and codes.max() <= 7
        s = (w.reshape(-1, BLOCK).abs().amax(1, keepdim=True) / 7).half().float()
        absmax = (torch.round(w.reshape(-1, BLOCK) / s).clamp_(-8, 7) * s).reshape(w.shape)
        assert errs[2] <= (absmax - w).square().mean().item()
        assert torch.equal(quantize(torch.zeros(1, 32), 4)[0], torch.zeros(1, 32, dtype=torch.int8))

        # Our MoE block against the transformers implementation, on real hidden states.
        assert self.bits == {"experts": 16, "rest": 16}
        layer = len(self.blocks) // 2
        block, seen = self.blocks[layer], []
        hook = block.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
        self.trick = Trick()
        self.model(ids[:1, :128].to(self.device), use_cache=False)
        hook.remove()
        x = seen[0]
        theirs = type(block)(self.model.config)
        theirs.load_state_dict({k: v.float().cpu() for k, v in block.state_dict().items()})
        want, got = theirs(x.cpu()), block(x).cpu()
        err = ((got - want).norm() / want.norm()).item()
        assert err < 1e-4, f"MoE block differs from transformers: relative error {err}"

        # Trick identities: dropping nothing is exact; dropping all but the top expert is top-1.
        from tricks import DropExperts, TopK

        def out(trick):
            self.trick = trick
            y = block(x)
            self.trick = Trick()
            return y

        assert torch.equal(out(DropExperts(0.0)), out(Trick()))
        assert torch.equal(out(TopK(block.gate.top_k)), out(Trick()))
        assert torch.allclose(out(DropExperts(1.0)), out(TopK(1)), atol=1e-5)
        return err
