use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("soup-install-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("latest/download")).unwrap();
        Self(path)
    }

    fn release(&self) {
        let script = r#"set -eu
case $(uname -s) in Darwin) os=macos ;; *) os=linux ;; esac
case $(uname -m) in x86_64) arch=amd64 ;; *) arch=arm64 ;; esac
name=provider-soup-$os-$arch.tar.gz
cd "$1/latest/download"
tar -C "$(dirname "$2")" -czf "$name" provider-soup
if command -v sha256sum >/dev/null; then sha256sum "$name"; else shasum -a 256 "$name"; fi > SHA256SUMS"#;
        let made = Command::new("sh")
            .args(["-c", script, "sh"])
            .arg(&self.0)
            .arg(env!("CARGO_BIN_EXE_provider-soup"))
            .status()
            .unwrap();
        assert!(made.success());
    }

    fn install(&self) -> Output {
        Command::new("sh")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/install.sh"))
            .env(
                "PROVIDER_SOUP_RELEASES_URL",
                format!("file://{}", self.0.display()),
            )
            .env("PROVIDER_SOUP_PREFIX", self.0.join("bin"))
            .env_remove("PROVIDER_SOUP_VERSION")
            .output()
            .unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_installer_puts_a_checked_program_in_place() {
    let folder = Folder::new("good");
    folder.release();
    for _ in 0..2 {
        let ran = folder.install();
        let said = String::from_utf8_lossy(&ran.stdout).into_owned();
        assert!(ran.status.success(), "{ran:?}");
        assert!(said.contains(concat!(
            "Installed provider-soup ",
            env!("CARGO_PKG_VERSION")
        )));
    }
    let version = Command::new(folder.0.join("bin/provider-soup"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(version.status.success());
}

#[test]
fn the_installer_refuses_a_download_that_does_not_match() {
    let folder = Folder::new("bad");
    folder.release();
    let sums = folder.0.join("latest/download/SHA256SUMS");
    let text = fs::read_to_string(&sums).unwrap();
    let (_, name) = text.split_once(' ').unwrap();
    fs::write(&sums, format!("{} {name}", "0".repeat(64))).unwrap();
    let ran = folder.install();
    assert!(!ran.status.success());
    assert!(String::from_utf8_lossy(&ran.stderr).contains("does not match its checksum"));
    assert!(!folder.0.join("bin/provider-soup").exists());
}
