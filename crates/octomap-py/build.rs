// Lets the extension link on macOS whatever tool drives the build (pip from the
// sdist, cargo, maturin): Python symbols resolve when the interpreter loads it.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
