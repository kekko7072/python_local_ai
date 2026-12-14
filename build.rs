//! Records the resolved rust_local_ai version so Python can report it, and
//! lets the extension find the OS Swift runtime on macOS.

use std::{env, fs, path::Path};

fn main() {
    let lock = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    let version = fs::read_to_string(&lock)
        .ok()
        .and_then(|text| {
            let mut lines = text.lines();
            while let Some(line) = lines.next() {
                if line == "name = \"rust_local_ai\"" {
                    let next = lines.next()?;
                    return next
                        .strip_prefix("version = \"")
                        .and_then(|v| v.strip_suffix('"'))
                        .map(str::to_owned);
                }
            }
            None
        })
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=RUST_LOCAL_AI_VERSION={version}");

    // rust_local_ai's Apple bridge is Swift. For deployment targets below
    // macOS 12, the SDK links libswift_Concurrency as a weak
    // `@rpath/libswift_Concurrency.dylib`, and rust_local_ai's own rpath does
    // not reach this crate (Cargo does not pass link args on to dependents).
    // Without this the library silently fails to load and the first Apple
    // generation aborts the Python process.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    }
}
