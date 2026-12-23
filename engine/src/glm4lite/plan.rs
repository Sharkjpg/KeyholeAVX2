//! Where GLM-4.7-Flash's weights would sit on a PC of `vram_gb` and `ram_gb`, by the engine's rule for Qwen4-35B-A3B
//! (docs/architecture.md, "Where the experts sit"): VRAM takes every fixed weight (the attention, the dense layer, the
//! shared experts, the router, the embedding's rows are read on the CPU and stay in RAM, the output matrix), the keys
//! of the context, and a spare of the engine's own; the hot routed experts fill what is left; locked RAM holds the
//! others; the drive holds nothing a token reads where VRAM and RAM hold every expert.
//!
//! The keys of a position are MLA's latent and rotated key (`Config::key_len`, 576 values a layer), so a context costs
//! 47 x 576 x 2 bytes = 54,144 bytes a position in f16, 1.77 GB at 32,768 positions and 10.98 GB at 202,752. The plan
//! is arithmetic on the file's header; nothing is measured.

use super::Config;
use crate::gguf::Gguf;
use std::fmt;

/// The engine's own spare (gpu.rs, 500 MB) and the launchers' and the app's (`KEYHOLE_SPARE_GB`, 0.6 GB).
pub const SPARE_GB: f64 = 1.1;
/// What the plan leaves the OS and the desktop of a 32 GB PC: Linux with KDE Plasma under Wayland (not measured here).
pub const OS_GB: f64 = 6.0;

pub struct Plan {
    pub fixed_gb: f64,
    pub embd_gb: f64,
    pub head_gb: f64,
    pub expert_mb: f64,
    pub experts: usize,
    pub keys_gb: f64,
    pub ctx: usize,
    pub vram_experts: usize,
    pub ram_experts: usize,
    pub drive_experts: usize,
    pub vram_gb: f64,
    pub ram_gb: f64,
}

impl Plan {
    pub fn of(g: &Gguf, c: &Config, vram_gb: f64, ram_gb: f64, ctx: usize) -> Plan {
        let (mut fixed, mut experts_bytes, mut embd, mut head) = (0u64, 0u64, 0u64, 0u64);
        for (name, t) in &g.tensors {
            let b = t.bytes() as u64;
            let layer = name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
            if layer.is_some_and(|l| l >= c.layers) {
                head += b;
            } else if name.contains("_exps") {
                experts_bytes += b;
            } else if name.starts_with("token_embd") {
                embd += b;
            } else {
                fixed += b;
            }
        }
        let n_experts = (c.layers - c.dense) * c.experts;
        let expert = experts_bytes as f64 / n_experts.max(1) as f64;
        let keys = (c.layers * c.key_len() * 2 * ctx) as f64;
        let gb = 1e9;
        let room = (vram_gb * gb - fixed as f64 - keys - SPARE_GB * gb).max(0.0);
        let vram_experts = ((room / expert) as usize).min(n_experts);
        let ram_room = (ram_gb - OS_GB) * gb - embd as f64;
        let ram_experts = ((ram_room.max(0.0) / expert) as usize).min(n_experts - vram_experts);
        Plan {
            fixed_gb: fixed as f64 / gb,
            embd_gb: embd as f64 / gb,
            head_gb: head as f64 / gb,
            expert_mb: expert / 1e6,
            experts: n_experts,
            keys_gb: keys / gb,
            ctx,
            vram_experts,
            ram_experts,
            drive_experts: n_experts - vram_experts - ram_experts,
            vram_gb,
            ram_gb,
        }
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "plan for {} GB of VRAM and {} GB of RAM, {} positions (computed from the header, not measured):", self.vram_gb, self.ram_gb, self.ctx)?;
        writeln!(f, "  VRAM: fixed weights {:.2} GB, keys {:.2} GB (f16), spare {SPARE_GB} GB, then {} of {} routed experts ({:.2} MB each)", self.fixed_gb, self.keys_gb, self.vram_experts, self.experts, self.expert_mb)?;
        writeln!(f, "  RAM (leaving {OS_GB} GB to the OS): the embedding's rows {:.2} GB and {} experts, {:.2} GB locked", self.embd_gb, self.ram_experts, self.ram_experts as f64 * self.expert_mb / 1e3)?;
        writeln!(f, "  drive: {} experts{}", self.drive_experts, if self.drive_experts == 0 { ", so no token reads it" } else { "" })?;
        write!(f, "  drafting head in the file: {:.2} GB (VRAM if it is used, out of the experts' share)", self.head_gb)
    }
}
