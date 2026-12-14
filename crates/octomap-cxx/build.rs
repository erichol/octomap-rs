use std::path::PathBuf;

fn main() {
    let mut build = cxx_build::bridge("src/lib.rs");
    build.std("c++17").compile("octomap_cxx_bridge");

    // Copy the generated CXX header into `include/octomap_rs.h` for downstream C++/ROS 2 builds.
    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        let generated = PathBuf::from(&out_dir).join("cxxbridge/include/octomap-cxx/src/lib.rs.h");
        let dest = PathBuf::from("include/octomap_rs.h");
        if generated.exists() {
            let _ = std::fs::create_dir_all("include");
            let _ = std::fs::copy(&generated, &dest);
        }
    }

    println!("cargo:rerun-if-changed=src/lib.rs");
}
