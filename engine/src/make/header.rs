//! A GGUF file's header as stored: each key-value pair's bytes, kept to be written again as they are,
//! and the tensor infos; and a header written as llama.cpp's gguf.cpp writes one.

use crate::gguf;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// The GGUF version llama.cpp writes.
pub const VERSION: u32 = 3;

/// GGUF's value types used here.
const U16: u32 = 2;
const U32: u32 = 4;
const I32: u32 = 5;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// One key-value pair: its key, and the whole entry's bytes (key, value type, value) as stored.
pub struct Kv {
    pub key: String,
    pub raw: Vec<u8>,
}

impl Kv {
    /// The value, if it is a single integer.
    pub fn int(&self) -> Option<i64> {
        let at = 8 + u64::from_le_bytes(self.raw[..8].try_into().unwrap()) as usize;
        let typ = u32::from_le_bytes(self.raw[at..at + 4].try_into().unwrap());
        let v = &self.raw[at + 4..];
        Some(match typ {
            0 => v[0] as i64,
            1 => v[0] as i8 as i64,
            2 => u16::from_le_bytes([v[0], v[1]]) as i64,
            3 => i16::from_le_bytes([v[0], v[1]]) as i64,
            4 => u32::from_le_bytes(v[..4].try_into().unwrap()) as i64,
            5 => i32::from_le_bytes(v[..4].try_into().unwrap()) as i64,
            10 | 11 => i64::from_le_bytes(v[..8].try_into().unwrap()),
            _ => return None,
        })
    }
}

/// A key-value entry as gguf.cpp writes it.
fn entry(key: &str, typ: u32, value: &[u8]) -> Vec<u8> {
    let mut raw = (key.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(key.as_bytes());
    raw.extend_from_slice(&typ.to_le_bytes());
    raw.extend_from_slice(value);
    raw
}

pub fn kv_u16(key: &str, v: u16) -> Vec<u8> {
    entry(key, U16, &v.to_le_bytes())
}

pub fn kv_u32(key: &str, v: u32) -> Vec<u8> {
    entry(key, U32, &v.to_le_bytes())
}

pub fn kv_i32(key: &str, v: i32) -> Vec<u8> {
    entry(key, I32, &v.to_le_bytes())
}

#[cfg(test)]
pub fn kv_string(key: &str, v: &str) -> Vec<u8> {
    let mut value = (v.len() as u64).to_le_bytes().to_vec();
    value.extend_from_slice(v.as_bytes());
    entry(key, STRING, &value)
}

/// One tensor's info: name, dimensions (innermost first), ggml type, and offset from the data's start.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub name: String,
    pub dims: Vec<u64>,
    pub typ: u32,
    pub offset: u64,
}

pub struct Header {
    pub version: u32,
    pub kvs: Vec<Kv>,
    pub infos: Vec<Info>,
    pub alignment: u64,
    /// Where the tensors' data begins: the end of the tensor infos, rounded up to the alignment.
    pub data: u64,
}

impl Header {
    /// The integer value of a key, if the header has it.
    pub fn int(&self, key: &str) -> Option<i64> {
        self.kvs.iter().find(|kv| kv.key == key).and_then(Kv::int)
    }

    pub fn read(path: &Path) -> io::Result<Header> {
        let mut r = Bytes { file: File::open(path)?, buf: vec![], at: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(invalid(format!("{} is not a GGUF file", path.display())));
        }
        let version = r.u32()?;
        let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
        let mut kvs = vec![];
        for _ in 0..n_kv {
            let start = r.at;
            let key = r.string()?;
            let typ = r.u32()?;
            r.skip(typ, false)?;
            kvs.push(Kv { key, raw: r.buf[start..r.at].to_vec() });
        }
        let mut infos = vec![];
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                return Err(invalid(format!("tensor {name} has {n_dims} dimensions; ggml has 4 at most")));
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<io::Result<Vec<_>>>()?;
            let (typ, offset) = (r.u32()?, r.u64()?);
            infos.push(Info { name, dims, typ, offset });
        }
        let alignment = match kvs.iter().find(|kv| kv.key == "general.alignment") {
            Some(kv) => kv.int().filter(|&a| a > 0).ok_or_else(|| invalid("general.alignment is not a positive integer".into()))? as u64,
            None => 32,
        };
        let data = (r.at as u64).div_ceil(alignment) * alignment;
        Ok(Header { version, kvs, infos, alignment, data })
    }
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// The start of a file, read as far as it is parsed.
struct Bytes {
    file: File,
    buf: Vec<u8>,
    at: usize,
}

impl Bytes {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        if n > 1 << 30 {
            return Err(invalid(format!("a header field of {n} bytes")));
        }
        while self.buf.len() < self.at + n {
            let old = self.buf.len();
            self.buf.resize(old + (self.at + n - old).max(1 << 20), 0);
            let got = self.file.read(&mut self.buf[old..])?;
            self.buf.truncate(old + got);
            if got == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ends inside its header"));
            }
        }
        self.at += n;
        Ok(&self.buf[self.at - n..self.at])
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    /// Steps over one value of GGUF type `typ`.
    fn skip(&mut self, typ: u32, in_array: bool) -> io::Result<()> {
        match (scalar(typ), typ) {
            (Some(size), _) => drop(self.take(size)?),
            (None, STRING) => drop(self.string()?),
            (None, ARRAY) if !in_array => {
                let (of, n) = (self.u32()?, self.u64()?);
                match scalar(of) {
                    Some(size) => drop(self.take(size.checked_mul(n as usize).ok_or_else(|| invalid("an array too long".into()))?)?),
                    None => (0..n).try_for_each(|_| self.skip(of, true))?,
                }
            }
            _ => return Err(invalid(format!("a value of GGUF type {typ}{}", if in_array { " in an array" } else { "" }))),
        }
        Ok(())
    }
}

/// The size of a GGUF scalar type.
fn scalar(typ: u32) -> Option<usize> {
    match typ {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// As ggml_n_dims: the dimensions up to the last one above 1, at least one.
fn n_dims(dims: &[u64]) -> usize {
    (1..dims.len()).rev().find(|&i| dims[i] > 1).map_or(1, |i| i + 1)
}

/// Bytes of a tensor of ggml type `typ` and these dimensions, if it is one of the types make reads
/// or writes and its rows are whole blocks.
pub fn data_bytes(typ: u32, dims: &[u64]) -> Option<u64> {
    let (per, bytes) = match typ {
        gguf::F32 => (1, 4),
        gguf::F16 | gguf::BF16 => (1, 2),
        gguf::Q4_0 | gguf::IQ4_NL => (32, 18),
        gguf::Q8_0 => (32, 34),
        _ => return None,
    };
    let n: u64 = dims.iter().product();
    (dims.first().copied().unwrap_or(1) % per == 0).then_some(n / per * bytes)
}

/// A header as gguf.cpp's gguf_write_to_buf writes one: the magic, version 3, the counts, the key-value
/// pairs, the tensor infos (each with as many dimensions as ggml_n_dims gives), and zeros to the
/// alignment.
pub fn write(kvs: &[Vec<u8>], infos: &[Info], alignment: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(infos.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    kvs.iter().for_each(|kv| out.extend_from_slice(kv));
    for t in infos {
        out.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        out.extend_from_slice(t.name.as_bytes());
        let n = n_dims(&t.dims);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        (0..n).for_each(|i| out.extend_from_slice(&t.dims.get(i).copied().unwrap_or(1).to_le_bytes()));
        out.extend_from_slice(&t.typ.to_le_bytes());
        out.extend_from_slice(&t.offset.to_le_bytes());
    }
    out.resize((out.len() as u64).div_ceil(alignment) as usize * alignment as usize, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_reads_back_as_written() {
        let dir = std::env::temp_dir().join(format!("keyhole-make-header-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("h.gguf");
        let mut tokens = (3u64).to_le_bytes().to_vec();
        for t in ["a", "bc", "def"] {
            tokens.extend_from_slice(&(t.len() as u64).to_le_bytes());
            tokens.extend_from_slice(t.as_bytes());
        }
        let mut array = STRING.to_le_bytes().to_vec();
        array.extend_from_slice(&tokens);
        let kvs = vec![kv_string("general.architecture", "qwen4exp"), entry("tokenizer.ggml.tokens", ARRAY, &array), kv_u16("split.count", 2), kv_i32("split.tensors.count", -5)];
        let infos = vec![
            Info { name: "a.weight".into(), dims: vec![64, 3], typ: gguf::Q8_0, offset: 0 },
            Info { name: "b.weight".into(), dims: vec![7, 1, 1], typ: gguf::F32, offset: 224 },
            Info { name: "c.weight".into(), dims: vec![32, 1, 4], typ: gguf::BF16, offset: 256 },
        ];
        let bytes = write(&kvs, &infos, 32);
        assert_eq!(bytes.len() % 32, 0);
        std::fs::write(&path, &bytes).unwrap();
        let h = Header::read(&path).unwrap();
        assert_eq!((h.version, h.alignment, h.data), (3, 32, bytes.len() as u64));
        assert_eq!(h.kvs.iter().map(|kv| &kv.raw).collect::<Vec<_>>(), kvs.iter().collect::<Vec<_>>());
        assert_eq!((h.int("split.count"), h.int("split.tensors.count"), h.int("general.architecture")), (Some(2), Some(-5), None));
        // Trailing dimensions of 1 are not written, as ggml_n_dims counts them; inner ones are.
        assert_eq!(h.infos[1].dims, [7]);
        assert_eq!(h.infos[2].dims, [32, 1, 4]);
        assert_eq!(h.infos[0], infos[0]);
        assert_eq!((data_bytes(gguf::Q8_0, &[64, 3]), data_bytes(gguf::Q8_0, &[4, 8]), data_bytes(gguf::BF16, &[4, 8])), (Some(204), None, Some(64)));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
