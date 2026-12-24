//! The service that starts provider-soup when the user logs in: a systemd user unit on Linux, a
//! launchd agent on macOS.

use crate::socket::current_user;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MARK: &str = "Written by provider-soup enable. provider-soup disable removes it.";
const UNIT: &str = "provider-soup.service";
const LABEL: &str = "com.borril.provider-soup";
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(20);
const POLL: Duration = Duration::from_millis(200);

/// The part of the operating system that starts services for a user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manager {
    /// systemd, through `systemctl --user`.
    Systemd,
    /// launchd, through `launchctl`.
    Launchd,
}

/// What is where the service's file belongs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// No file.
    Nothing,
    /// The file of the service for this settings folder, and its text.
    Ours(String),
    /// The file of the service for another settings folder.
    OtherFolder,
    /// A file provider-soup did not write.
    Foreign,
}

/// What a service runs.
#[derive(Clone, Debug)]
pub struct Job {
    /// The program's file.
    pub program: PathBuf,
    /// Its arguments.
    pub args: Vec<String>,
    /// Environment variables besides the settings folder. Never a key.
    pub env: Vec<(String, String)>,
    /// The file its output is added to.
    pub log: PathBuf,
}

/// The service of one settings folder. There is one service per user.
#[derive(Clone, Debug)]
pub struct Service {
    manager: Manager,
    file: PathBuf,
    tool: PathBuf,
    settings: PathBuf,
}

impl Service {
    /// The service for a settings folder on this computer, or none when this system has no
    /// manager provider-soup knows, or no home folder.
    pub fn here(settings: &Path) -> Option<Self> {
        let folder = |name: &str| {
            let folder = std::env::var_os(name).map(PathBuf::from);
            folder.filter(|folder| folder.is_absolute())
        };
        if cfg!(target_os = "linux") {
            let config = folder("XDG_CONFIG_HOME")
                .or_else(|| folder("HOME").map(|home| home.join(".config")))?;
            let file = config.join("systemd/user").join(UNIT);
            Some(Self::new(
                Manager::Systemd,
                file,
                "systemctl".into(),
                settings,
            ))
        } else if cfg!(target_os = "macos") {
            let agents = folder("HOME")?.join("Library/LaunchAgents");
            let file = agents.join(format!("{LABEL}.plist"));
            Some(Self::new(
                Manager::Launchd,
                file,
                "launchctl".into(),
                settings,
            ))
        } else {
            None
        }
    }

    /// A service whose file is `file`, controlled by running `tool`.
    pub fn new(manager: Manager, file: PathBuf, tool: PathBuf, settings: &Path) -> Self {
        Self {
            manager,
            file,
            tool,
            settings: settings.to_path_buf(),
        }
    }

    /// The manager that runs it.
    pub fn manager(&self) -> Manager {
        self.manager
    }

    /// The file that describes it to the manager.
    pub fn file(&self) -> &Path {
        &self.file
    }

    /// Checks that the manager runs for this user.
    ///
    /// # Errors
    ///
    /// Returns why it cannot be used.
    pub fn check(&self) -> Result<(), String> {
        match self.manager {
            Manager::Systemd => self.run(&["show-environment"]).map(drop).map_err(|why| {
                format!("systemd does not run services for your user here, which is usual in containers. {why}")
            }),
            Manager::Launchd => self
                .run(&["print", &domain()?])
                .map(drop)
                .map_err(|why| format!("launchd has no desktop session for your user. {why}")),
        }
    }

    /// Looks at the service's file.
    pub fn found(&self) -> Found {
        if let Err(e) = std::fs::symlink_metadata(&self.file)
            && e.kind() == ErrorKind::NotFound
        {
            return Found::Nothing;
        }
        let Ok(text) = std::fs::read_to_string(&self.file) else {
            return Found::Foreign;
        };
        if !text.contains(MARK) {
            Found::Foreign
        } else if self
            .settings_line()
            .is_ok_and(|line| text.contains(line.as_str()))
        {
            Found::Ours(text)
        } else {
            Found::OtherFolder
        }
    }

    /// Whether the service for this settings folder starts when the user logs in. Without a
    /// file of ours this runs no other program.
    pub fn is_on(&self) -> bool {
        matches!(self.found(), Found::Ours(_))
            && match self.manager {
                Manager::Systemd => {
                    let state = self.command(&["is-enabled", UNIT]).output();
                    state.map_or(true, |state| state.stdout.trim_ascii() != b"disabled")
                }
                Manager::Launchd => true,
            }
    }

    /// The process of the running service.
    pub fn pid(&self) -> Option<u32> {
        let pid = match self.manager {
            Manager::Systemd => self.run(&["show", "--property=MainPID", UNIT]).ok()?,
            Manager::Launchd => self.run(&["list", LABEL]).ok()?,
        };
        let mark = match self.manager {
            Manager::Systemd => "MainPID=",
            Manager::Launchd => "\"PID\" = ",
        };
        let (_, rest) = pid.split_once(mark)?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok().filter(|pid| *pid != 0)
    }

    /// Whether programs the manager starts get the environment variable `name`.
    pub fn sees(&self, name: &str) -> bool {
        match self.manager {
            Manager::Systemd => self.run(&["show-environment"]).is_ok_and(|all| {
                let mut names = all.lines().filter_map(|line| line.split_once('='));
                names.any(|(known, _)| known == name)
            }),
            Manager::Launchd => self
                .run(&["getenv", name])
                .is_ok_and(|value| !value.trim().is_empty()),
        }
    }

    /// The text of the file for `job`.
    ///
    /// # Errors
    ///
    /// Returns which path the manager could not read.
    pub fn text(&self, job: &Job) -> Result<String, String> {
        let program = readable(&job.program)?;
        let log = readable(&job.log)?;
        let env: Result<Vec<_>, _> = job.env.iter().map(|(n, v)| self.env_line(n, v)).collect();
        let env = std::iter::once(self.settings_line()?)
            .chain(env?)
            .collect::<String>();
        Ok(match self.manager {
            Manager::Systemd if program.contains(['"', '\'', '\\']) => {
                return Err(format!(
                    "systemd cannot run {program}, because its path has a quote or a backslash."
                ));
            }
            Manager::Systemd => {
                let args: String = job.args.iter().map(|arg| " ".to_owned() + arg).collect();
                format!(
                    "# {MARK}\n\
                     [Unit]\n\
                     Description=provider-soup, one local API for every model provider\n\
                     StartLimitIntervalSec=60\n\
                     StartLimitBurst=5\n\
                     \n\
                     [Service]\n\
                     ExecStart={}{args}\n\
                     {env}\
                     StandardOutput=append:{}\n\
                     UMask=0077\n\
                     Restart=on-failure\n\
                     RestartSec=2\n\
                     TimeoutStopSec=30\n\
                     \n\
                     [Install]\n\
                     WantedBy=default.target\n",
                    quoted(program),
                    log.replace('%', "%%")
                )
            }
            Manager::Launchd => {
                let words = std::iter::once(program).chain(job.args.iter().map(String::as_str));
                let words: String = words
                    .map(|word| format!("    <string>{}</string>\n", escaped(word)))
                    .collect();
                let log = escaped(log);
                format!(
                    r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- {MARK} -->
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array>
{words}  </array>
  <key>EnvironmentVariables</key>
  <dict>
{env}  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>Umask</key>
  <integer>63</integer>
  <key>StandardOutPath</key>
  <string>{log}</string>
  <key>StandardErrorPath</key>
  <string>{log}</string>
</dict>
</plist>
"#
                )
            }
        })
    }

    /// Writes the file and has the manager start the service at every login from now on. Call
    /// it only when [`Service::found`] is not somebody else's file.
    ///
    /// # Errors
    ///
    /// Returns what failed.
    pub fn install(&self, text: &str) -> Result<(), String> {
        let folder = self.file.parent().unwrap_or(Path::new("/"));
        let new = folder.join(format!(".provider-soup.{}.new", std::process::id()));
        let written = std::fs::create_dir_all(folder)
            .and_then(|()| std::fs::write(&new, text))
            .and_then(|()| std::fs::rename(&new, &self.file));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&new);
            return Err(format!("Could not write {}: {e}.", self.file.display()));
        }
        match self.manager {
            Manager::Systemd => {
                self.run(&["daemon-reload"])?;
                self.run(&["enable", UNIT]).map(drop)
            }
            Manager::Launchd => self.run(&["enable", &target()?]).map(drop),
        }
    }

    /// Starts it with the text installed last, stopping it first when it runs.
    ///
    /// # Errors
    ///
    /// Returns what failed.
    pub fn restart(&self) -> Result<(), String> {
        match self.manager {
            Manager::Systemd => {
                let _ = self.run(&["reset-failed", UNIT]);
                self.run(&["restart", UNIT]).map(drop)
            }
            Manager::Launchd => {
                self.unload()?;
                self.load()
            }
        }
    }

    /// Starts it when it does not run.
    ///
    /// # Errors
    ///
    /// Returns what failed.
    pub fn start(&self) -> Result<(), String> {
        match self.manager {
            Manager::Systemd => {
                let _ = self.run(&["reset-failed", UNIT]);
                self.run(&["start", UNIT]).map(drop)
            }
            Manager::Launchd => match self.run(&["kickstart", &target()?]) {
                Ok(_) => Ok(()),
                Err(_) => self.load(),
            },
        }
    }

    /// Stops it until the next login or [`Service::start`]. On macOS this only asks it to stop.
    ///
    /// # Errors
    ///
    /// Returns what failed.
    pub fn stop(&self) -> Result<(), String> {
        match self.manager {
            Manager::Systemd => self.run(&["stop", UNIT]).map(drop),
            Manager::Launchd => self.run(&["kill", "SIGTERM", &target()?]).map(drop),
        }
    }

    /// Stops it, and has it start at no login any more. Call it only when [`Service::found`] is
    /// [`Found::Ours`].
    ///
    /// # Errors
    ///
    /// Returns what failed. The file stays when the manager did not let go of the service.
    pub fn remove(&self) -> Result<(), String> {
        match self.manager {
            Manager::Systemd => {
                self.run(&["disable", "--now", UNIT])?;
            }
            Manager::Launchd => self.unload()?,
        }
        std::fs::remove_file(&self.file)
            .map_err(|e| format!("Could not delete {}: {e}.", self.file.display()))?;
        if self.manager == Manager::Systemd {
            let _ = self.run(&["daemon-reload"]);
            let _ = self.run(&["reset-failed", UNIT]);
        }
        Ok(())
    }

    fn load(&self) -> Result<(), String> {
        let file = readable(&self.file)?;
        let domain = domain()?;
        let deadline = Instant::now() + UNLOAD_TIMEOUT;
        loop {
            match self.run(&["bootstrap", &domain, file]) {
                Err(_) if Instant::now() < deadline => std::thread::sleep(POLL),
                done => return done.map(drop),
            }
        }
    }

    fn unload(&self) -> Result<(), String> {
        let target = target()?;
        let _ = self.run(&["bootout", &target]);
        let deadline = Instant::now() + UNLOAD_TIMEOUT;
        while self.run(&["print", &target]).is_ok() {
            if Instant::now() > deadline {
                return Err("The service is still stopping. Try again.".into());
            }
            std::thread::sleep(POLL);
        }
        Ok(())
    }

    fn settings_line(&self) -> Result<String, String> {
        self.env_line("PROVIDER_SOUP_HOME", readable(&self.settings)?)
    }

    fn env_line(&self, name: &str, value: &str) -> Result<String, String> {
        let value = readable(Path::new(value))?;
        Ok(match self.manager {
            Manager::Systemd => format!("Environment={}\n", quoted(&format!("{name}={value}"))),
            Manager::Launchd => format!(
                "    <key>{}</key>\n    <string>{}</string>\n",
                escaped(name),
                escaped(value)
            ),
        })
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(&self.tool);
        if self.manager == Manager::Systemd {
            command.arg("--user");
        }
        command.args(args).stdin(Stdio::null());
        command
    }

    fn run(&self, args: &[&str]) -> Result<String, String> {
        let tool = self.tool.display();
        let output = self.command(args).output().map_err(|e| match e.kind() {
            ErrorKind::NotFound => format!("There is no {tool} here."),
            _ => format!("Could not run {tool}: {e}."),
        })?;
        if output.status.success() {
            return Ok(String::from_utf8_lossy(&output.stdout).into_owned());
        }
        let said = String::from_utf8_lossy(&output.stderr);
        let said: Vec<&str> = said.split_whitespace().collect();
        let step = args.first().copied().unwrap_or_default();
        Err(if said.is_empty() {
            format!("{tool} {step} failed.")
        } else {
            format!("{tool} {step} failed: {}", said.join(" "))
        })
    }
}

fn domain() -> Result<String, String> {
    let user = current_user().map_err(|e| format!("Could not find out who you are: {e}."))?;
    Ok(format!("gui/{user}"))
}

fn target() -> Result<String, String> {
    Ok(format!("{}/{LABEL}", domain()?))
}

fn readable(path: &Path) -> Result<&str, String> {
    path.to_str()
        .filter(|text| !text.chars().any(char::is_control))
        .ok_or_else(|| {
            format!(
                "A service cannot use {:?}, because of the characters in its name.",
                path.display()
            )
        })
}

fn quoted(text: &str) -> String {
    let text = text
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('%', "%%");
    format!("\"{text}\"")
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
