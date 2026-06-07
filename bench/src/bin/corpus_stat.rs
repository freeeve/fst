//! Builds a "term<TAB>value" corpus with the (forked) `fst` crate under a
//! counting global allocator, reporting allocation operations and bytes for one
//! `MapBuilder::memory` build, and optionally writing the serialized FST so its
//! bytes can be compared against a baseline (byte-identical conformance check).
//! Allocation counts are deterministic, so this measures the E3 SmallVec change
//! reliably even on a contended machine.
//!
//!     cargo run --release --bin corpus_stat -- <corpus> [fst_out_path]

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use fst::MapBuilder;

struct Counting;

static OPS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        OPS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        OPS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, ns: usize) -> *mut u8 {
        OPS.fetch_add(1, Relaxed);
        BYTES.fetch_add(ns as u64, Relaxed);
        System.realloc(p, l, ns)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: corpus_stat <corpus> [fst_out]");
    let out = args.next();

    let text = fs::read_to_string(&path).expect("read corpus");
    let mut kvs: Vec<(Vec<u8>, u64)> = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once('\t').expect("term<TAB>value");
        kvs.push((k.as_bytes().to_vec(), v.parse().expect("u64")));
    }
    let nkeys = kvs.len();

    let ops0 = OPS.load(Relaxed);
    let bytes0 = BYTES.load(Relaxed);
    let mut b = MapBuilder::memory();
    for (k, v) in &kvs {
        b.insert(k, *v).expect("sorted distinct keys");
    }
    let fst = b.into_inner().expect("finish fst");
    let ops = OPS.load(Relaxed) - ops0;
    let bytes = BYTES.load(Relaxed) - bytes0;

    println!("keys                 {nkeys}");
    println!("fst bytes            {}", fst.len());
    println!("alloc ops (build)    {ops}");
    println!("alloc bytes (build)  {bytes}");
    println!("alloc ops / key      {:.4}", ops as f64 / nkeys as f64);
    println!("alloc bytes / key    {:.2}", bytes as f64 / nkeys as f64);

    if let Some(out) = out {
        fs::write(&out, &fst).expect("write fst");
        println!("wrote fst            {out}");
    }
}
