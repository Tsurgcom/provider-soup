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
        self.install_from("/bin/sh").output().unwrap()
    }

    fn install_from(&self, shell: &str) -> Command {
        let mut command = Command::new("sh");
        command
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/install.sh"))
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HOME", self.0.join("home"))
            .env("SHELL", shell)
            .env("PROVIDER_SOUP_KEY_STORE", "file")
            .env(
                "PROVIDER_SOUP_RELEASES_URL",
                format!("file://{}", self.0.display()),
            )
            .env("PROVIDER_SOUP_PREFIX", self.0.join("bin"));
        command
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
fn the_installer_sets_up_tab_completion_for_the_users_shell() {
    let folder = Folder::new("completions");
    folder.release();
    let bash = ".local/share/bash-completion/completions/provider-soup";
    let fish = ".config/fish/completions/provider-soup.fish";
    for (shell, file) in [("/usr/bin/bash", bash), ("/bin/fish", fish)] {
        let ran = folder.install_from(shell).output().unwrap();
        assert!(ran.status.success(), "{ran:?}");
        let file = folder.0.join("home").join(file);
        let said = String::from_utf8_lossy(&ran.stdout).into_owned();
        assert!(said.contains(file.to_str().unwrap()), "{said}");
        let script = fs::read_to_string(file).unwrap();
        assert!(script.contains("provider-soup"), "{script}");
    }
}

#[test]
fn a_completion_problem_does_not_fail_the_installation() {
    let folder = Folder::new("no-completions");
    folder.release();
    fs::create_dir_all(folder.0.join("home")).unwrap();
    fs::write(folder.0.join("home/.local"), "in the way").unwrap();
    let mut homeless = folder.install_from("/bin/bash");
    homeless.env_remove("HOME");
    let runs = [
        folder.install_from("/bin/bash"),
        folder.install_from("/bin/zsh"),
        homeless,
    ];
    for mut run in runs {
        let ran = run.output().unwrap();
        assert!(ran.status.success(), "{ran:?}");
        assert!(!String::from_utf8_lossy(&ran.stdout).contains("Tab completion"));
        assert!(ran.stderr.is_empty(), "{ran:?}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn an_update_restarts_an_enabled_service_and_no_other() {
    let folder = Folder::new("service");
    folder.release();
    let tools = folder.0.join("tools");
    let calls = folder.0.join("calls");
    fs::create_dir_all(&tools).unwrap();
    let fake = format!("#!/bin/sh\necho \"$*\" >>'{}'\n", calls.display());
    let written = Command::new("sh")
        .args(["-c", r#"printf %s "$2" >"$1" && chmod 755 "$1""#, "sh"])
        .arg(tools.join("systemctl"))
        .arg(fake)
        .status()
        .unwrap();
    assert!(written.success());
    let path = format!("{}:{}", tools.display(), std::env::var("PATH").unwrap());
    let install = || {
        let ran = folder.install_from("/bin/sh").env("PATH", &path).output();
        let ran = ran.unwrap();
        assert!(ran.status.success(), "{ran:?}");
        String::from_utf8(ran.stdout).unwrap()
    };
    let advice = "provider-soup stop, then provider-soup start";

    assert!(!install().contains(advice));
    let units = folder.0.join("home/.config/systemd/user");
    fs::create_dir_all(&units).unwrap();
    let unit = units.join("provider-soup.service");
    fs::write(&unit, "[Service]\nExecStart=/bin/true\n").unwrap();
    assert!(install().contains(advice));
    assert!(!calls.exists());

    fs::write(&unit, "# Written by provider-soup enable.\n").unwrap();
    assert!(!install().contains(advice));
    let calls = fs::read_to_string(calls).unwrap();
    assert_eq!(calls, "--user try-restart provider-soup.service\n");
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
