// The source hash the loader checks (polyzero/native.py): FNV-1a 64 over src/*.rs sorted by file name, each as
// name + NUL + bytes + NUL. std only.
use std::fs;

fn main() {
    let mut names: Vec<String> = fs::read_dir("src")
        .expect("src")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".rs"))
        .collect();
    names.sort();
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for n in &names {
        eat(n.as_bytes());
        eat(&[0]);
        eat(&fs::read(format!("src/{}", n)).expect("read"));
        eat(&[0]);
        println!("cargo:rerun-if-changed=src/{}", n);
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rustc-env=PZ_SRC_HASH={}", h);
}
