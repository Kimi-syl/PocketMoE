use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=native");
    if env::var_os("CARGO_FEATURE_METAL").is_none()
        || env::var("CARGO_CFG_TARGET_VENDOR").unwrap() != "apple"
    {
        return;
    }
    if !env::var("HOST").unwrap().contains("apple") {
        println!(
            "cargo:warning=Apple SDK unavailable on this host, Rust type checking only. Native linkage requires an Apple host."
        );
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let sdk = if target.ends_with("ios-sim") {
        "iphonesimulator"
    } else if target.ends_with("ios") {
        "iphoneos"
    } else {
        "macosx"
    };
    let arch = if target.starts_with("aarch64") {
        "arm64"
    } else {
        "x86_64"
    };
    let min = match sdk {
        "iphoneos" => "-miphoneos-version-min=17.0",
        "iphonesimulator" => "-mios-simulator-version-min=17.0",
        _ => "-mmacosx-version-min=14.0",
    };
    let src = env::current_dir().unwrap().join("native");
    let run = |args: &[&str]| {
        let status = Command::new("xcrun")
            .args(["-sdk", sdk])
            .args(args)
            .current_dir(&out)
            .status()
            .expect("xcrun");
        assert!(status.success(), "xcrun failed: {args:?}");
    };
    run(&[
        "metal",
        "-std=metal3.0",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-c",
        src.join("pocket.metal").to_str().unwrap(),
        "-o",
        "pocket.air",
    ]);
    run(&["metallib", "pocket.air", "-o", "pocket.metallib"]);
    let bytes = fs::read(out.join("pocket.metallib")).unwrap();
    let array = bytes
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(",");
    fs::write(
        out.join("shader_bytes.h"),
        format!("static const unsigned char libraryBytes[] = {{{array}}};"),
    )
    .unwrap();
    run(&[
        "clang++",
        "-std=c++17",
        "-O3",
        "-fobjc-arc",
        "-arch",
        arch,
        min,
        "-I.",
        "-c",
        src.join("metal_backend.mm").to_str().unwrap(),
        "-o",
        "backend.o",
    ]);
    run(&["libtool", "-static", "-o", "libpmoe_gpu.a", "backend.o"]);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=pmoe_gpu");
    for framework in ["Metal", "Foundation"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=c++");
}
