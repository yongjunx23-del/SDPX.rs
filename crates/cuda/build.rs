use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cpp_dir = manifest_dir.join("cpp");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    for rel in [
        "include/sdpx_cuda_api.h",
        "src/cuda_dyn.hpp",
        "src/rns_tables.hpp",
        "src/rns_kernels.cuh",
        "src/rns_int8_engine.cpp",
    ] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(rel).display());
    }
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=AR");

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let obj = out_dir.join("rns_int8_engine.o");
    let lib = out_dir.join("libsdpx_cuda.a");

    let mut cmd = Command::new(&cxx);
    cmd.arg("-O3")
        .arg("-std=c++20")
        .arg("-c")
        .arg(cpp_dir.join("src/rns_int8_engine.cpp"))
        .arg("-I")
        .arg(cpp_dir.join("include"))
        .arg("-o")
        .arg(&obj);
    #[cfg(not(target_os = "windows"))]
    cmd.arg("-fPIC");

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke C++ compiler `{cxx}`: {e}"));
    assert!(
        status.success(),
        "C++ compilation of rns_int8_engine.cpp failed with {status}"
    );

    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke archiver `{ar}`: {e}"));
    assert!(
        status.success(),
        "archiving libsdpx_cuda.a failed with {status}"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=sdpx_cuda");
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dl");
    }
}
