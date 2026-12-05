//! The GGUF header: where each tensor's bytes are in the file, the settings, the vocabulary.
//!
//! A model split into several files (`NAME-00001-of-00002.gguf`, ...; llama.cpp's gguf-split)
//! reads as one: given any of them, `read` reads them all, and each tensor knows its file.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// ggml tensor types the engine reads.
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q5_1: u32 = 7;
pub const Q8_0: u32 = 8;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;
pub const Q4_K: u32 = crate::kquants::Q4_K;
pub const Q5_K: u32 = crate::kquants::Q5_K;
pub const Q6_K: u32 = crate::kquants::Q6_K;
pub const IQ4_XS: u32 = crate::kquants::IQ4_XS;

pub struct Tensor {
    pub dims: Vec<u64>, // innermost first, as stored
    pub typ: u32,
    pub offset: u64,   // of its first byte in its file
    pub file: PathBuf, // the file it is in
}

impl Tensor {
    pub fn bytes(&self) -> usize {
        // Bytes of a block, and its weights.
        let (bytes, weights) = match self.typ {
            F32 => (128, 32),
            Q8_0 => (34, 32),
            Q4_0 | IQ4_NL => (18, 32),
            Q5_1 => (24, 32),
            F16 | BF16 => (64, 32),
            t => match crate::kquants::Kq::of(t) {
                Some(kq) => (kq.block_bytes(), 256),
                None => panic!("ggml tensor type {t} is not one the engine reads"),
            },
        };
        self.dims.iter().product::<u64>() as usize * bytes / weights
    }
}

pub struct Gguf {
    pub ints: HashMap<String, u64>,       // every integer-valued setting
    pub floats: HashMap<String, f64>,     // every float-valued setting
    pub strings: HashMap<String, String>, // every string-valued setting (general.architecture, tokenizer.ggml.pre, ...)
    pub arrays: HashMap<String, Vec<u64>>, // every array of integers but the token types
    pub tokens: Vec<String>,          // the vocabulary, as stored
    pub merges: Vec<String>,          // byte-pair merges, best first, each "left right"
    pub token_types: Vec<u32>,        // per token: 1 normal, 2 unknown, 3 control, 4 user-defined, 6 byte, ...
    pub tensors: HashMap<String, Tensor>,
    /// The tensors `take` gave another file's entry: `bytes` reads them from their own file.
    pub taken: HashSet<String>,
    /// With KEYHOLE_LORA, the adapter that `bytes` merges into the tensors it names (lora.rs).
    pub lora: Option<crate::lora::Adapter>,
}

impl Gguf {
    /// Gives the tensors that `which` chooses, of those this file and `other` (a file of the same
    /// model) both hold, the other's entry: its packing, offset and file. Their shapes must agree.
    /// Returns how many were given. For measuring two files of one model (KEYHOLE_MIX, qwen4.rs).
    pub fn take(&mut self, other: Gguf, which: impl Fn(&str, &Tensor, &Tensor) -> bool) -> usize {
        for (name, theirs) in other.tensors {
            if self.tensors.get(&name).is_some_and(|own| which(&name, own, &theirs)) {
                assert!(self.tensors[&name].dims == theirs.dims, "{name} is of another shape in the other file");
                self.tensors.insert(name.clone(), theirs);
                self.taken.insert(name);
            }
        }
        self.taken.len()
    }

    /// The integer setting whose key ends with `suffix`, e.g. ".block_count".
    pub fn int(&self, suffix: &str) -> u64 {
        let found = self.ints.iter().find(|(key, _)| key.ends_with(suffix));
        *found.unwrap_or_else(|| panic!("the model file has no {suffix} setting")).1
    }

    pub fn float(&self, suffix: &str) -> f64 {
        let found = self.floats.iter().find(|(key, _)| key.ends_with(suffix));
        *found.unwrap_or_else(|| panic!("the model file has no {suffix} setting")).1
    }

    pub fn tensor(&self, name: &str, typ: u32) -> &Tensor {
        let t = self.tensors.get(name).unwrap_or_else(|| panic!("the model file has no tensor {name}"));
        assert_eq!(t.typ, typ, "{name} is stored as ggml type {}, expected {typ}", t.typ);
        t
    }

    /// A whole tensor, packed as stored (with an adapter's pair merged into it, if `lora` has one).
    pub fn bytes(&self, file: &mut File, name: &str, typ: u32) -> io::Result<Vec<u8>> {
        let t = self.tensor(name, typ);
        let mut bytes = vec![0; t.bytes()];
        let mut own = match self.taken.contains(name) {
            true => Some(File::open(&t.file)?),
            false => None,
        };
        let file = own.as_mut().unwrap_or(file);
        file.seek(SeekFrom::Start(t.offset))?;
        file.read_exact(&mut bytes)?;
        if let Some(lora) = &self.lora {
            lora.merge(name, t, &mut bytes);
        }
        Ok(bytes)
    }

    pub fn f32s(&self, file: &mut File, name: &str) -> io::Result<Vec<f32>> {
        Ok(f32s(&self.bytes(file, name, F32)?))
    }
}

/// Tokens -> text. The vocabulary is stored GPT-2 style: one character per byte, with the
/// bytes that do not print (space, newline, ...) moved up to U+0100 and beyond.
pub fn text(vocab: &[String], ids: &[u32]) -> String {
    String::from_utf8_lossy(&bytes(vocab, ids)).into_owned()
}

/// The bytes of the tokens' text. A character can span two tokens, so one token's bytes may be half a character.
pub fn bytes(vocab: &[String], ids: &[u32]) -> Vec<u8> {
    let mut bytes = vec![];
    for &id in ids {
        for c in vocab[id as usize].chars().map(|c| c as u32) {
            bytes.push(match c {
                0..=255 => c,
                256..=288 => c - 256,       // bytes 0..=32
                289..=322 => c - 289 + 127, // bytes 127..=160
                323 => 173,
                _ => b'?' as u32,
            } as u8);
        }
    }
    bytes
}

pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

fn u32le(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn u64le(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn string(r: &mut impl Read) -> io::Result<String> {
    let mut b = vec![0; u64le(r)? as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

enum Value {
    Int(u64),
    Float(f64),
    Str(String),
    Strings(Vec<String>),
    Ints(Vec<u64>), // an array of integers of any width
    Other,
}

/// Consumes one value of GGUF type `t`.
fn value<R: Read>(r: &mut R, t: u32) -> io::Result<Value> {
    let size = match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => return Ok(Value::Str(string(r)?)),
        9 => {
            let (of, n) = (u32le(r)?, u64le(r)?);
            if of == 8 {
                return Ok(Value::Strings((0..n).map(|_| string(r)).collect::<io::Result<_>>()?));
            }
            let mut ints = vec![];
            for _ in 0..n {
                if let Value::Int(v) = value(r, of)? {
                    ints.push(v);
                }
            }
            return Ok(if matches!(of, 0..=5 | 10 | 11) { Value::Ints(ints) } else { Value::Other });
        }
        _ => return Err(invalid(format!("unknown GGUF value type {t}"))),
    };
    let mut b = [0u8; 8];
    r.read_exact(&mut b[..size])?;
    Ok(match t {
        6 => Value::Float(f32::from_le_bytes(b[..4].try_into().unwrap()) as f64),
        12 => Value::Float(f64::from_le_bytes(b)),
        7 => Value::Other,
        _ => Value::Int(u64::from_le_bytes(b)),
    })
}

/// The header of a model: of this file, or if it is one of several (`split.count`), of all of them.
pub fn read(path: &Path) -> io::Result<Gguf> {
    let mut g = read_one(path)?;
    let count = g.ints.get("split.count").copied().unwrap_or(1);
    if count > 1 {
        // llama.cpp's names: NAME-00001-of-00002.gguf, ...
        let name = path.to_string_lossy();
        let end = format!("-of-{count:05}.gguf");
        let stem = name.strip_suffix(&end).and_then(|s| s.get(..s.len().saturating_sub(6))).ok_or_else(|| invalid(format!("{name} is one of {count} files but not named as such")))?;
        for i in 1..=count {
            let other = PathBuf::from(format!("{stem}-{i:05}{end}"));
            if other.as_path() == path {
                continue;
            }
            let o = read_one(&other)?;
            g.tensors.extend(o.tensors);
            // A setting in several files (split.no) keeps the value it has in `path`.
            o.ints.into_iter().for_each(|(k, v)| _ = g.ints.entry(k).or_insert(v));
            o.floats.into_iter().for_each(|(k, v)| _ = g.floats.entry(k).or_insert(v));
            o.strings.into_iter().for_each(|(k, v)| _ = g.strings.entry(k).or_insert(v));
            o.arrays.into_iter().for_each(|(k, v)| _ = g.arrays.entry(k).or_insert(v));
            for (mine, theirs) in [(&mut g.tokens, o.tokens), (&mut g.merges, o.merges)] {
                if mine.is_empty() {
                    *mine = theirs;
                }
            }
            if g.token_types.is_empty() {
                g.token_types = o.token_types;
            }
        }
        let total = g.ints.get("split.tensors.count").copied();
        if total.is_some_and(|t| t != g.tensors.len() as u64) {
            return Err(invalid(format!("{name}: its {count} files hold {} tensors, not {total:?}", g.tensors.len())));
        }
    }
    Ok(g)
}

fn read_one(path: &Path) -> io::Result<Gguf> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(invalid(format!("{} is not a GGUF file", path.display())));
    }
    let _version = u32le(&mut r)?;
    let (n_tensors, n_settings) = (u64le(&mut r)?, u64le(&mut r)?);
    let (mut ints, mut floats, mut strings, mut tokens) = (HashMap::new(), HashMap::new(), HashMap::new(), vec![]);
    let (mut merges, mut token_types, mut arrays) = (vec![], vec![], HashMap::new());
    for _ in 0..n_settings {
        let key = string(&mut r)?;
        let t = u32le(&mut r)?;
        match value(&mut r, t)? {
            Value::Int(v) => drop(ints.insert(key, v)),
            Value::Float(v) => drop(floats.insert(key, v)),
            Value::Str(v) => drop(strings.insert(key, v)),
            Value::Strings(v) if key == "tokenizer.ggml.tokens" => tokens = v,
            Value::Strings(v) if key == "tokenizer.ggml.merges" => merges = v,
            Value::Ints(v) if key == "tokenizer.ggml.token_type" => token_types = v.iter().map(|&t| t as u32).collect(),
            Value::Ints(v) => drop(arrays.insert(key, v)),
            _ => {}
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..n_tensors {
        let name = string(&mut r)?;
        let n_dims = u32le(&mut r)?;
        let dims = (0..n_dims).map(|_| u64le(&mut r)).collect::<io::Result<Vec<_>>>()?;
        let (typ, offset) = (u32le(&mut r)?, u64le(&mut r)?);
        tensors.push((name, Tensor { dims, typ, offset, file: path.to_path_buf() }));
    }
    // Offsets in the header count from the start of the data, which is aligned.
    let align = ints.get("general.alignment").copied().unwrap_or(32);
    let data = r.stream_position()?.div_ceil(align) * align;
    for (_, t) in &mut tensors {
        t.offset += data;
    }
    Ok(Gguf { ints, floats, strings, arrays, tokens, merges, token_types, tensors: tensors.into_iter().collect(), taken: HashSet::new(), lora: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_k_quant_tensor_takes_its_blocks_bytes() {
        // An expert's matrices of 2,048 by 512 (a model as wide as Qwen4-35B-A3B, with experts as wide),
        // in Q4_K and Q6_K; and Q8_0's and F32's sizes as they were.
        let tensor = |typ: u32, dims: &[u64]| Tensor { dims: dims.to_vec(), typ, offset: 0, file: PathBuf::new() };
        assert_eq!(tensor(Q4_K, &[2048, 512]).bytes(), 589_824);
        assert_eq!(tensor(Q6_K, &[512, 2048]).bytes(), 860_160);
        assert_eq!(tensor(Q4_K, &[2048, 512, 256]).bytes(), 256 * 589_824);
        assert_eq!((tensor(Q8_0, &[2560, 2]).bytes(), tensor(F32, &[7]).bytes()), (2 * 2720, 28));
    }
}
