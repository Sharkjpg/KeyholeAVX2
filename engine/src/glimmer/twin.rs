//! A plan carried out on the processor by the kernels' twins, with the card's bits: slow, for a card's proof and for tests without one.

use super::plan::{Buf, Kind, Plan, Slice, Step};
use super::Exec;
use crate::nemo_kernels::Bound;
use std::collections::HashMap;

pub(super) struct Twin(HashMap<Buf, Vec<u32>>);

impl Twin {
    pub fn new(buffers: &[(Buf, usize)]) -> Twin {
        Twin(buffers.iter().map(|&(buf, bytes)| (buf, vec![0; bytes.div_ceil(4)])).collect())
    }

    fn at(&mut self, s: Slice) -> *mut u8 {
        let memory = self.0.get_mut(&s.buf).unwrap_or_else(|| panic!("no {:?}", s.buf));
        assert!(s.at % 4 == 0 && s.at + s.bytes <= 4 * memory.len(), "{s:?} of {} bytes", 4 * memory.len());
        // Safety: inside the vector.
        unsafe { (memory.as_mut_ptr() as *mut u8).add(s.at) }
    }
}

impl Exec for Twin {
    fn write(&mut self, to: Slice, bytes: &[u8]) {
        assert!(bytes.len() <= to.bytes);
        let at = self.at(to);
        // Safety: a place of this memory, long enough.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
    }

    fn read(&mut self, from: Slice) -> Vec<f32> {
        let at = self.at(from) as *const f32;
        // Safety: a place of this memory; every pattern of bits is a float.
        unsafe { std::slice::from_raw_parts(at, from.bytes / 4) }.to_vec()
    }

    fn steps(&mut self, steps: &[Step]) {
        for step in steps {
            let places = step.binds.iter().map(|&s| (self.at(s), s.bytes)).collect();
            // Safety: places of this memory, used by this kernel alone; two of them overlap only where neither is written.
            let bound = unsafe { Bound::new(places) };
            (step.kernel.twin)(&bound, step.groups);
        }
    }

    fn run(&mut self, _: Kind, plan: &Plan, outs: &[Slice]) -> Vec<f32> {
        self.steps(&plan.steps);
        outs.iter().flat_map(|&out| self.read(out)).collect()
    }
}
