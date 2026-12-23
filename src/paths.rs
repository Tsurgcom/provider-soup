//! Where provider-soup keeps its files.

use std::ffi::OsString;
use std::path::PathBuf;

/// The folder holding `credentials.toml`, `config.toml` and the user's own `providers/`.
/// `PROVIDER_SOUP_HOME` names it directly; otherwise it is `provider-soup` under
/// `XDG_CONFIG_HOME` or `~/.config`.
pub fn config_dir() -> Option<PathBuf> {
    config_dir_from(|name| std::env::var_os(name))
}

/// [`config_dir`] with the environment read through `variable`.
pub fn config_dir_from(variable: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let folder = |name: &str| variable(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    folder("PROVIDER_SOUP_HOME").or_else(|| {
        folder("XDG_CONFIG_HOME")
            .filter(|dir| dir.is_absolute())
            .or_else(|| folder("HOME").map(|home| home.join(".config")))
            .map(|dir| dir.join("provider-soup"))
    })
}
