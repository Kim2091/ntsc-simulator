//! Puts the icon and version details into the Windows programs.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    winresource::WindowsResource::new()
        .set_icon("assets/icon.ico")
        .set("ProductName", "NTSC Composite Simulator")
        .set("FileDescription", "NTSC Composite Simulator")
        .compile()
        .expect("embedding assets/icon.ico");
}
