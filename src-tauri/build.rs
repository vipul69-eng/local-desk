fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=native/macos_ocr.m");
        println!("cargo:rerun-if-changed=native/macos_window.m");
        println!("cargo:rerun-if-changed=native/macos_screen.m");
        println!("cargo:rerun-if-changed=native/macos_ax.m");
        println!("cargo:rerun-if-changed=native/macos_voice.m");
        cc::Build::new()
            .file("native/macos_ocr.m")
            .file("native/macos_window.m")
            .file("native/macos_screen.m")
            .file("native/macos_ax.m")
            .file("native/macos_voice.m")
            .flag("-fobjc-arc")
            .compile("macos_native");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=ApplicationServices");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=CoreImage");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=ImageIO");
        println!("cargo:rustc-link-lib=framework=ScreenCaptureKit");
        println!("cargo:rustc-link-lib=framework=Speech");
        println!("cargo:rustc-link-lib=framework=Vision");

        if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
            let plist_path = std::path::Path::new(&manifest_dir).join("Info.plist");
            if plist_path.exists() {
                println!("cargo:rerun-if-changed=Info.plist");
                println!(
                    "cargo:rustc-link-arg-bins=-Wl,-sectcreate,__TEXT,__info_plist,{}",
                    plist_path.display()
                );
            }
        }
    }

    tauri_build::build();
}
