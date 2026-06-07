#![allow(warnings)]

// Swap the global allocator to mimalloc when built with `--features mimalloc`
// (E1: testing whether a faster allocator, not fst itself, explains a build gap
// vs. the Go port). The default build keeps the system allocator.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::iter::FromIterator;
use std::sync::Arc;
use std::time::Duration;

use fnv::FnvHashSet;
use fst::raw::{Builder, Fst};

use criterion::{
    criterion_group, criterion_main, Bencher, Benchmark, Criterion, Throughput,
};

const WORDS: &str = include_str!("../../data/words-10000");
const WORDS_BIG: &str = include_str!("../../data/words-100000");
const WIKI_URLS: &str = include_str!("../../data/wiki-urls-100000");

fn all(c: &mut Criterion) {
    build(c);
    search(c);
}

fn build(c: &mut Criterion) {
    define_corpus(c, "build", "fst/set", WORDS.as_bytes(), move |b| {
        let words = get_words();
        b.iter(|| {
            let set = fst::Set::from_iter(&words).unwrap();
            assert_eq!(words.len(), set.len());
        });
    });

    define_corpus(c, "build", "fst/map", WORDS.as_bytes(), move |b| {
        let words = get_words_outputs();
        b.iter(|| {
            let map = fst::Map::from_iter(words.iter().cloned()).unwrap();
            assert_eq!(words.len(), map.len());
        });
    });

    define_corpus(c, "build", "hash/set", WORDS.as_bytes(), move |b| {
        let words = get_words();
        b.iter(|| {
            let mut set = HashSet::new();
            for word in &words {
                set.insert(word);
            }
            assert_eq!(words.len(), set.len());
        });
    });

    define_corpus(c, "build", "hash/map", WORDS.as_bytes(), move |b| {
        let words = get_words_outputs();
        b.iter(|| {
            let mut map = HashMap::new();
            for &(ref word, len) in &words {
                map.insert(word, len);
            }
            assert_eq!(words.len(), map.len());
        });
    });

    define_corpus(c, "build", "btree/set", WORDS.as_bytes(), move |b| {
        let words = get_words();
        b.iter(|| {
            let mut set = BTreeSet::new();
            for word in &words {
                set.insert(word);
            }
            assert_eq!(words.len(), set.len());
        });
    });

    define_corpus(c, "build", "btree/map", WORDS.as_bytes(), move |b| {
        let words = get_words_outputs();
        b.iter(|| {
            let mut map = BTreeMap::new();
            for &(ref word, len) in &words {
                map.insert(word, len);
            }
            assert_eq!(words.len(), map.len());
        });
    });

    build_corpus(c);
}

// build_corpus benches a single full Map build over an external corpus file
// named by the FST_BENCH_CORPUS environment variable (one "key<TAB>value" line
// per entry, keys pre-sorted bytewise). When the variable is unset the bench is
// not registered, so the default suite is unchanged. This isolates a large,
// real-world build the way the small in-repo word lists cannot.
fn build_corpus(c: &mut Criterion) {
    let path = match env::var("FST_BENCH_CORPUS") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };
    let entries = load_corpus(&path);
    let total_bytes: u64 = entries.iter().map(|(k, _)| k.len() as u64).sum();
    let nkeys = entries.len();
    // Builds of multi-million-key corpora take seconds, so few samples fit in any
    // sane window; smaller corpora build in milliseconds, where many samples give
    // criterion the statistics it needs to resolve small (e.g. allocator) deltas.
    // FST_BENCH_SAMPLES / FST_BENCH_MEAS_SECS override the defaults for repeated
    // averaging runs.
    let sample_size = env::var("FST_BENCH_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if nkeys <= 1_500_000 { 50 } else { 10 });
    let meas_secs = env::var("FST_BENCH_MEAS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20u64);
    let benchmark = Benchmark::new("fst/map", move |b| {
        b.iter(|| {
            let map =
                fst::Map::from_iter(entries.iter().map(|(k, v)| (k, *v)))
                    .unwrap();
            assert_eq!(nkeys, map.len());
        });
    })
    .throughput(Throughput::Bytes(total_bytes))
    .sample_size(sample_size)
    .warm_up_time(Duration::from_secs(2))
    .measurement_time(Duration::from_secs(meas_secs));
    c.bench("build_corpus", benchmark);
}

// load_corpus reads a "key<TAB>value" corpus file into sorted (key, value)
// pairs. Keys are taken verbatim as bytes; values parse as decimal u64.
fn load_corpus(path: &str) -> Vec<(Vec<u8>, u64)> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read corpus {path}: {e}"));
    let mut entries = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.splitn(2, '\t');
        let key = it.next().unwrap();
        let val: u64 = it
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or_else(|_| panic!("bad value in corpus line: {line:?}"));
        entries.push((key.as_bytes().to_vec(), val));
    }
    entries
}

fn search(c: &mut Criterion) {
    let lists = &[("words", WORDS_BIG), ("wikiurls", WIKI_URLS)];

    for &(name, list) in lists {
        let group = format!("search/{}", name);
        define(c, &group, "fst/contains", move |b| {
            let keys = get_keys(list);
            let set = fst::Set::from_iter(&keys).unwrap();

            let mut i = 0;
            b.iter(|| {
                assert!(set.contains(&keys[i]));
                i = (i + 1) % keys.len();
            });
        });
    }
    for &(name, list) in lists {
        let group = format!("search/{}", name);
        define(c, &group, "btree/contains", move |b| {
            let keys = get_keys(list);
            let set = BTreeSet::from_iter(&keys);

            let mut i = 0;
            b.iter(|| {
                assert!(set.contains(&keys[i]));
                i = (i + 1) % keys.len();
            });
        });
    }
    for &(name, list) in lists {
        let group = format!("search/{}", name);
        define(c, &group, "hash/contains", move |b| {
            let keys = get_keys(list);
            let set: HashSet<&String> = HashSet::from_iter(&keys);

            let mut i = 0;
            b.iter(|| {
                assert!(set.contains(&keys[i]));
                i = (i + 1) % keys.len();
            });
        });
    }
    for &(name, list) in lists {
        let group = format!("search/{}", name);
        define(c, &group, "hashfnv/contains", move |b| {
            let keys = get_keys(list);
            let set = FnvHashSet::from_iter(&keys);

            let mut i = 0;
            b.iter(|| {
                assert!(set.contains(&keys[i]));
                i = (i + 1) % keys.len();
            });
        });
    }
}

fn get_words() -> Vec<String> {
    WORDS.lines().map(|s| s.to_owned()).collect()
}

fn get_words_outputs() -> Vec<(String, u64)> {
    WORDS.lines().map(|s| (s.to_owned(), s.len() as u64)).collect()
}

fn get_keys(s: &str) -> Vec<String> {
    s.lines().map(str::to_owned).collect()
}

fn define(
    c: &mut Criterion,
    group_name: &str,
    bench_name: &str,
    bench: impl FnMut(&mut Bencher) + 'static,
) {
    let benchmark = Benchmark::new(bench_name, bench)
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));
    c.bench(group_name, benchmark);
}

fn define_corpus(
    c: &mut Criterion,
    group_name: &str,
    bench_name: &str,
    corpus: &[u8],
    bench: impl FnMut(&mut Bencher) + 'static,
) {
    let tput = Throughput::Bytes(corpus.len() as u64);
    let benchmark = Benchmark::new(bench_name, bench)
        .throughput(tput)
        .sample_size(30)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(5));
    c.bench(group_name, benchmark);
}

criterion_group!(g, all);
criterion_main!(g);
