use provider_soup::service::{Found, Job, Manager, Service};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "soup service 100% {}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("bin")).unwrap();
        Self(path)
    }

    fn tool(&self, name: &str, script: &str) -> PathBuf {
        let file = self.0.join("bin").join(name);
        let write = r#"printf %s "$2" >"$1" && chmod 755 "$1""#;
        let written = Command::new("sh")
            .args(["-c", write, "sh"])
            .arg(&file)
            .arg(script)
            .status()
            .unwrap();
        assert!(written.success());
        file
    }

    fn calls(&self) -> Vec<String> {
        let calls = fs::read_to_string(self.0.join("calls")).unwrap_or_default();
        calls.lines().map(str::to_owned).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn job(program: &str) -> Job {
    Job {
        program: program.into(),
        args: vec!["serve".into(), "--port".into(), "8790".into()],
        env: vec![("PROVIDER_SOUP_KEY_STORE".into(), "file".into())],
        log: "/home/a b/100%/server.log".into(),
    }
}

fn service(manager: Manager, settings: &str) -> Service {
    let tool = "/nonexistent/tool".into();
    Service::new(
        manager,
        "/nonexistent/file".into(),
        tool,
        Path::new(settings),
    )
}

#[test]
fn the_unit_escapes_what_systemd_would_read_differently() {
    let unit = service(Manager::Systemd, r#"/home/a b/100%/so"up\"#)
        .text(&job("/home/a b/100%/provider-soup"))
        .unwrap();
    for line in [
        r#"ExecStart="/home/a b/100%%/provider-soup" serve --port 8790"#,
        r#"Environment="PROVIDER_SOUP_HOME=/home/a b/100%%/so\"up\\""#,
        r#"Environment="PROVIDER_SOUP_KEY_STORE=file""#,
        "StandardOutput=append:/home/a b/100%%/server.log",
        "Restart=on-failure",
        "WantedBy=default.target",
    ] {
        assert!(unit.lines().any(|found| found == line), "{line}\n{unit}");
    }
}

#[test]
fn the_agent_escapes_xml() {
    let agent = service(Manager::Launchd, "/Users/a & b/<soup>")
        .text(&job("/Users/a & b/provider-soup"))
        .unwrap();
    for line in [
        "<string>/Users/a &amp; b/provider-soup</string>",
        "<string>8790</string>",
        "<string>/Users/a &amp; b/&lt;soup&gt;</string>",
        "<string>/home/a b/100%/server.log</string>",
    ] {
        assert!(
            agent.lines().any(|found| found.trim() == line),
            "{line}\n{agent}"
        );
    }
}

#[test]
fn paths_a_manager_cannot_use_are_refused() {
    let systemd = service(Manager::Systemd, "/soup");
    for program in ["/a\"b/soup", "/a'b/soup", "/a\\b/soup", "/a\nb/soup"] {
        assert!(systemd.text(&job(program)).is_err(), "{program}");
    }
    for manager in [Manager::Systemd, Manager::Launchd] {
        let settings = "/a\nExecStartPre=/bin/false";
        assert!(service(manager, settings).text(&job("/soup")).is_err());
    }
}

const LAUNCHCTL: &str = r#"#!/bin/sh
state=${0%/bin/*}
echo "$*" >>"$state/calls"
case $1 in
print)
	case $2 in
	*/com.borril.provider-soup) [ -e "$state/loaded" ] ;;
	*) true ;;
	esac
	;;
list) [ -e "$state/loaded" ] && printf '{\n\t"Label" = "x";\n\t"PID" = 4321;\n};\n' ;;
bootstrap) [ ! -e "$state/loaded" ] && touch "$state/loaded" ;;
bootout) rm "$state/loaded" 2>/dev/null ;;
kickstart | kill) [ -e "$state/loaded" ] ;;
enable) true ;;
*) exit 64 ;;
esac
"#;

#[tokio::test]
async fn launchd_is_asked_to_load_restart_and_unload_the_agent() {
    let folder = Folder::new();
    let tool = folder.tool("launchctl", LAUNCHCTL);
    let file = folder.0.join("LaunchAgents/com.borril.provider-soup.plist");
    let settings = folder.0.join("settings");
    let service = Service::new(Manager::Launchd, file.clone(), tool, &settings);
    let text = service.text(&job("/usr/bin/provider-soup")).unwrap();

    service.check().unwrap();
    assert_eq!(service.found(), Found::Nothing);
    assert!(!service.is_on());
    assert_eq!(service.pid(), None);

    service.install(&text).unwrap();
    service.restart().unwrap();
    assert_eq!(service.found(), Found::Ours(text.clone()));
    assert!(service.is_on());
    assert_eq!(service.pid(), Some(4321));
    service.restart().unwrap();
    service.stop().unwrap();
    service.start().unwrap();

    service.remove().unwrap();
    assert!(!file.exists());
    assert!(!folder.0.join("loaded").exists());
    let calls = folder.calls();
    let made = |start: &str| calls.iter().filter(|call| call.starts_with(start)).count();
    assert_eq!(made("bootstrap gui/"), 2, "{calls:?}");
    assert_eq!(made("kill SIGTERM gui/"), 1, "{calls:?}");
    assert_eq!(made("kickstart gui/"), 1, "{calls:?}");

    service.install(&text).unwrap();
    service.start().unwrap();
    assert!(folder.0.join("loaded").exists());
}

#[test]
fn a_file_of_someone_else_or_another_folder_is_recognised() {
    let folder = Folder::new();
    for manager in [Manager::Systemd, Manager::Launchd] {
        let file = folder.0.join(format!("{manager:?}"));
        let of = |settings: &str| {
            let tool = "/nonexistent/tool".into();
            Service::new(manager, file.clone(), tool, Path::new(settings))
        };
        let text = of("/one").text(&job("/soup")).unwrap();
        fs::write(&file, &text).unwrap();
        assert_eq!(of("/one").found(), Found::Ours(text));
        assert_eq!(of("/on").found(), Found::OtherFolder);
        assert_eq!(of("/one/more").found(), Found::OtherFolder);
        fs::write(&file, "[Service]\nExecStart=/bin/true\n").unwrap();
        assert_eq!(of("/one").found(), Found::Foreign);
        fs::remove_file(&file).unwrap();
        std::os::unix::fs::symlink("/nonexistent/target", &file).unwrap();
        assert_eq!(of("/one").found(), Found::Foreign);
    }
}

#[cfg(target_os = "linux")]
mod systemd {
    use super::Folder;
    use serde_json::Value;
    use std::fs;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::process::{Command, Output, Stdio};

    const SYSTEMCTL: &str = r#"#!/bin/sh
state=${0%/bin/*}
echo "$*" >>"$state/calls"
[ "$1" = --user ] || exit 64
shift
if [ -e "$state/off" ]; then
	echo "Failed to connect to bus: No medium found" >&2
	exit 1
fi
unit=$state/home/.config/systemd/user/provider-soup.service
pid=$(cat "$state/pid" 2>/dev/null)
alive() { [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
halt() {
	alive && kill -TERM "$pid"
	tries=0
	while alive && [ "$tries" -lt 200 ]; do
		sleep 0.05
		tries=$((tries + 1))
	done
	rm -f "$state/pid"
}
run() {
	alive && return 0
	line=$(sed -n 's/^ExecStart=//p' "$unit" | sed 's/%%/%/g')
	env=$(sed -n 's/^Environment=//p' "$unit" | sed 's/%%/%/g' | tr '\n' ' ')
	log=$(sed -n 's/^StandardOutput=append://p' "$unit" | sed 's/%%/%/g')
	eval "set -- $env $line"
	env -i HOME="$state/home" PATH="$PATH" PROVIDER_SOUP_PRICES_URL=http://127.0.0.1:1/ "$@" \
		>>"$log" 2>&1 </dev/null &
	echo $! >"$state/pid"
}
case $1 in
show-environment) echo "LANG=C"; cat "$state/env" 2>/dev/null || true ;;
daemon-reload | reset-failed) ;;
enable) touch "$state/enabled" ;;
disable) rm -f "$state/enabled"; [ "$2" = --now ] && halt ;;
is-enabled) if [ -e "$state/enabled" ]; then echo enabled; else echo disabled; exit 1; fi ;;
show) if alive; then echo "MainPID=$pid"; else echo "MainPID=0"; fi ;;
start) run ;;
stop) halt ;;
restart) halt; run ;;
*) exit 64 ;;
esac
"#;

    struct Home(Folder);

    impl Home {
        fn new() -> Self {
            let folder = Folder::new();
            folder.tool("systemctl", SYSTEMCTL);
            fs::create_dir_all(folder.0.join("home")).unwrap();
            Self(folder)
        }

        fn settings(&self) -> PathBuf {
            self.0.0.join("settings")
        }

        fn unit(&self) -> PathBuf {
            let units = self.0.0.join("home/.config/systemd/user");
            units.join("provider-soup.service")
        }

        fn command(&self, args: &[&str]) -> Command {
            let mut path = self.0.0.join("bin").into_os_string();
            path.push(":");
            path.push(std::env::var_os("PATH").unwrap());
            let mut command = Command::new(env!("CARGO_BIN_EXE_provider-soup"));
            command
                .args(args)
                .env_clear()
                .env("PATH", path)
                .env("HOME", self.0.0.join("home"))
                .env("PROVIDER_SOUP_HOME", self.settings())
                .env("PROVIDER_SOUP_KEY_STORE", "file")
                .env("PROVIDER_SOUP_PRICES_URL", "http://127.0.0.1:1/")
                .stdin(Stdio::null());
            command
        }

        fn run(&self, args: &[&str]) -> Output {
            self.command(args).output().unwrap()
        }

        fn ok(&self, args: &[&str]) -> String {
            let output = self.run(args);
            assert!(output.status.success(), "{args:?}: {}", all(&output));
            String::from_utf8(output.stdout).unwrap()
        }

        fn refused(&self, args: &[&str]) -> String {
            let output = self.run(args);
            assert_eq!(output.status.code(), Some(1), "{args:?}: {}", all(&output));
            all(&output)
        }

        fn status(&self) -> Value {
            serde_json::from_str(&self.ok(&["status", "--json"])).unwrap()
        }

        fn pid(&self) -> u64 {
            let state = fs::read_to_string(self.settings().join("server.json")).unwrap();
            let state: Value = serde_json::from_str(&state).unwrap();
            state["pid"].as_u64().unwrap()
        }

        fn service_pid(&self) -> u64 {
            let pid = fs::read_to_string(self.0.0.join("pid")).unwrap();
            pid.trim().parse().unwrap()
        }
    }

    impl Drop for Home {
        fn drop(&mut self) {
            let _ = fs::remove_file(self.0.0.join("off"));
            let _ = self.run(&["stop"]);
        }
    }

    fn all(output: &Output) -> String {
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        text(&output.stdout) + &text(&output.stderr)
    }

    #[test]
    fn enabling_takes_over_from_a_background_server_and_disabling_undoes_it() {
        let home = Home::new();
        home.ok(&["start", "--port", "0"]);
        let (before, url) = (home.pid(), home.status()["url"].clone());
        assert_eq!(home.status()["at_login"], false);
        assert!(home.0.calls().is_empty(), "{:?}", home.0.calls());

        let said = home.ok(&["enable"]);
        assert!(said.contains("loginctl enable-linger"), "{said}");
        let service = home.pid();
        assert_ne!(before, service);
        assert_eq!(service, home.service_pid());
        let status = home.status();
        assert_eq!(status["running"], true);
        assert_eq!(status["at_login"], true);
        assert_eq!(status["url"], url);

        home.ok(&["start", "--no-web"]);
        home.ok(&["enable"]);
        assert_eq!(home.pid(), service);

        let said = home.ok(&["close"]);
        assert!(said.contains("enable --no-web"), "{said}");
        home.ok(&["enable", "--no-web"]);
        assert_eq!(home.status()["url"], Value::Null);
        assert_ne!(home.pid(), service);

        home.ok(&["disable"]);
        assert!(!home.unit().exists());
        assert!(!home.0.0.join("enabled").exists());
        assert_eq!(home.status()["running"], false);
        assert_eq!(home.status()["at_login"], false);
        let calls = home.0.calls().len();
        assert!(home.ok(&["disable"]).contains("does not start at login"));
        assert_eq!(home.0.calls().len(), calls);
    }

    #[test]
    fn stopping_and_starting_go_through_the_service() {
        let home = Home::new();
        home.ok(&["enable", "--no-web"]);
        let said = home.ok(&["stop"]);
        assert!(said.contains("is stopped"), "{said}");
        assert!(said.contains("provider-soup disable"), "{said}");
        assert_eq!(home.status()["running"], false);
        assert_eq!(home.status()["at_login"], true);
        assert!(
            home.0
                .calls()
                .iter()
                .any(|call| call.starts_with("--user stop"))
        );
        assert!(home.ok(&["stop"]).contains("not running"));

        home.ok(&["start", "--port", "0"]);
        assert_eq!(home.pid(), home.service_pid());
        assert!(home.status()["url"].is_string());

        home.ok(&["stop"]);
        fs::write(home.0.0.join("off"), "").unwrap();
        home.ok(&["start", "--no-web"]);
        assert_eq!(home.status()["running"], true);
        let said = home.refused(&["disable"]);
        assert!(said.contains("Nothing was changed"), "{said}");
        home.ok(&["stop"]);
        assert_eq!(home.status()["running"], false);
    }

    #[test]
    fn without_systemd_nothing_changes() {
        let home = Home::new();
        fs::write(home.0.0.join("off"), "").unwrap();
        home.ok(&["start", "--no-web"]);
        let before = home.pid();
        let said = home.refused(&["enable", "--no-web"]);
        assert!(said.contains("Nothing was changed"), "{said}");
        assert_eq!(home.pid(), before);
        assert!(!home.0.0.join("home/.config").exists());
    }

    #[test]
    fn a_unit_that_is_not_ours_is_left_alone() {
        let home = Home::new();
        fs::create_dir_all(home.unit().parent().unwrap()).unwrap();
        let own = "[Service]\nExecStart=/usr/bin/provider-soup serve\n";
        let other = format!(
            "# Written by provider-soup enable. provider-soup disable removes it.\n{own}Environment=\"PROVIDER_SOUP_HOME=/elsewhere\"\n"
        );
        for text in [own, &other] {
            fs::write(home.unit(), text).unwrap();
            for command in ["enable", "disable"] {
                let said = home.refused(&[command]);
                assert!(said.contains("Nothing was changed"), "{said}");
                assert_eq!(fs::read_to_string(home.unit()).unwrap(), text);
            }
            assert_eq!(home.status()["at_login"], false);
        }
        let calls = home.0.calls();
        assert!(
            calls.iter().all(|call| call == "--user show-environment"),
            "{calls:?}"
        );
    }

    #[test]
    fn a_service_that_cannot_start_is_not_left_behind() {
        let home = Home::new();
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = taken.local_addr().unwrap().port().to_string();
        home.ok(&["start", "--no-web"]);
        let said = home.refused(&["enable", "--port", &port]);
        assert!(said.contains(&port), "{said}");
        assert!(
            said.contains("Start it with: provider-soup start"),
            "{said}"
        );
        assert!(!home.unit().exists());

        home.ok(&["enable", "--no-web"]);
        let unit = fs::read_to_string(home.unit()).unwrap();
        let said = home.refused(&["enable", "--port", &port]);
        assert!(said.contains("earlier settings again"), "{said}");
        assert_eq!(fs::read_to_string(home.unit()).unwrap(), unit);
        assert_eq!(home.status()["running"], true);
    }

    #[test]
    fn a_key_only_this_terminal_has_is_named_and_not_written_down() {
        let home = Home::new();
        let secret = "sk-only-in-this-terminal";
        let enable = || {
            let mut command = home.command(&["enable", "--no-web"]);
            let output = command.env("OPENROUTER_API_KEY", secret).output().unwrap();
            assert!(output.status.success(), "{}", all(&output));
            all(&output)
        };
        let said = enable();
        assert!(said.contains("OPENROUTER_API_KEY"), "{said}");
        assert!(said.contains("provider-soup connect openrouter"), "{said}");
        let unit = fs::read_to_string(home.unit()).unwrap();
        assert!(!said.contains(secret) && !unit.contains(secret));

        fs::write(
            home.0.0.join("env"),
            format!("OPENROUTER_API_KEY={secret}\n"),
        )
        .unwrap();
        assert!(!enable().contains("OPENROUTER_API_KEY"));
    }
}
