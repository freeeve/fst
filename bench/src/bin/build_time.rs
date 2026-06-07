//! Times a single `MapBuilder::memory` build of a "term<TAB>value" corpus and
//! prints the best (minimum) wall-clock milliseconds over `iters` builds. Unlike
//! the criterion bench it does exactly one timed build per iteration (criterion
//! forces >= 10 samples, which is too slow for multi-second multi-million-key
//! builds), and it uses the default allocator with no instrumentation, so the
//! timing is clean. Intended for paired baseline-vs-change A/B runs where the
//! per-round minimum and the cross-binary ratio cancel machine drift.
//!
//!     cargo run --release --bin build_time -- <corpus> [iters]

use std::fs;
use std::hint::black_box;
use std::time::Instant;

use fst::MapBuilder;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: build_time <corpus> [iters]");
    let iters: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(1);

    let text = fs::read_to_string(&path).expect("read corpus");
    let mut kvs: Vec<(Vec<u8>, u64)> = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once('\t').expect("term<TAB>value");
        kvs.push((k.as_bytes().to_vec(), v.parse().expect("u64")));
    }

    // Warm up once so first-touch costs don't land in a timed build.
    {
        let mut b = MapBuilder::memory();
        for (k, v) in &kvs {
            b.insert(k, *v).unwrap();
        }
        black_box(b.into_inner().unwrap());
    }

    let mut best_ms = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        let mut b = MapBuilder::memory();
        for (k, v) in &kvs {
            b.insert(k, *v).unwrap();
        }
        let out = b.into_inner().unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&out);
        if ms < best_ms {
            best_ms = ms;
        }
    }
    println!("{best_ms:.1}");
}
