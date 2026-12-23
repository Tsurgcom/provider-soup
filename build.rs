use std::{env, fmt::Write, fs, path::Path};

fn main() {
    println!("cargo::rerun-if-changed=providers");
    let root = env::var("CARGO_MANIFEST_DIR").expect("manifest dir");
    let dir = Path::new(&root).join("providers");
    let mut ids: Vec<String> = fs::read_dir(&dir)
        .expect("providers folder")
        .filter_map(Result::ok)
        .filter(|e| e.path().join("provider.toml").is_file())
        .map(|e| e.file_name().into_string().expect("UTF-8 provider folder"))
        .collect();
    ids.sort();
    let mut out = String::from("&[\n");
    for id in ids {
        let file = dir.join(&id).join("provider.toml");
        println!("cargo::rerun-if-changed={}", file.display());
        writeln!(out, "({id:?}, include_str!({file:?})),").expect("write");
    }
    out.push(']');
    let dest = Path::new(&env::var("OUT_DIR").expect("out dir")).join("builtin.rs");
    fs::write(dest, out).expect("write builtin.rs");
}
