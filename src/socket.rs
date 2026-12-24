//! The private socket through which the user's own programs reach the server.

use axum::serve::Listener;
use std::fs::{self, DirBuilder, Permissions};
use std::io::{Error, ErrorKind, Result};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use tokio::net::unix::SocketAddr;
use tokio::net::{UnixListener, UnixStream};

const NAME: &str = "provider-soup.sock";
const LONGEST: usize = 100;

/// Where the server of the settings folder `home` listens: `run/provider-soup.sock` in it. When
/// that path is too long for a socket, it is a file in `/tmp/provider-soup-<user ID>` named
/// after the path's FNV-1a hash.
///
/// # Errors
///
/// Returns why the user's ID could not be found.
pub fn path(home: &Path) -> Result<PathBuf> {
    let path = home.join("run").join(NAME);
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() <= LONGEST {
        return Ok(path);
    }
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    });
    let user = current_user()?;
    Ok(format!("/tmp/provider-soup-{user}/{hash:016x}.sock").into())
}

pub(crate) fn current_user() -> Result<u32> {
    let (one, _other) = UnixStream::pair()?;
    Ok(one.peer_cred()?.uid())
}

/// A socket that accepts only programs of one user. Its file is removed when it is dropped.
#[derive(Debug)]
pub struct Socket {
    listener: UnixListener,
    path: PathBuf,
    file: (u64, u64),
    user: u32,
}

impl Socket {
    /// Listens at `path`, in a folder only the user can open. A file left by a server that is
    /// gone is replaced.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::AddrInUse`] when a server may still use the socket, or why it could
    /// not be made.
    pub async fn bind(path: &Path) -> Result<Self> {
        let user = current_user()?;
        let folder = path.parent().unwrap_or(Path::new("/"));
        make_private(folder, user)?;
        remove_stale(path).await?;
        let listener = UnixListener::bind(path)?;
        fs::set_permissions(path, Permissions::from_mode(0o600))?;
        Ok(Self {
            listener,
            path: path.into(),
            file: identity(path)?,
            user,
        })
    }

    /// Accepts the user with this ID instead of the one running the program.
    #[must_use]
    pub fn for_user(mut self, user: u32) -> Self {
        self.user = user;
        self
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        if identity(&self.path).is_ok_and(|file| file == self.file) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Listener for Socket {
    type Io = UnixStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (UnixStream, SocketAddr) {
        loop {
            let (stream, address) = Listener::accept(&mut self.listener).await;
            if stream.peer_cred().is_ok_and(|peer| peer.uid() == self.user) {
                return (stream, address);
            }
        }
    }

    fn local_addr(&self) -> Result<SocketAddr> {
        self.listener.local_addr()
    }
}

fn identity(path: &Path) -> Result<(u64, u64)> {
    let file = fs::symlink_metadata(path)?;
    Ok((file.dev(), file.ino()))
}

fn make_private(folder: &Path, user: u32) -> Result<()> {
    match DirBuilder::new().mode(0o700).create(folder) {
        Err(error) if error.kind() != ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    let found = fs::symlink_metadata(folder)?;
    if !found.is_dir() || found.uid() != user {
        let message = format!("{} is not a folder of yours", folder.display());
        return Err(Error::new(ErrorKind::PermissionDenied, message));
    }
    if found.mode() & 0o777 != 0o700 {
        fs::set_permissions(folder, Permissions::from_mode(0o700))?;
    }
    Ok(())
}

async fn remove_stale(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
        Ok(file) if !file.file_type().is_socket() => {
            let message = format!("{} is not a socket", path.display());
            return Err(Error::new(ErrorKind::AlreadyExists, message));
        }
        Ok(_) => {}
    }
    match UnixStream::connect(path).await {
        Err(error) if error.kind() == ErrorKind::ConnectionRefused => fs::remove_file(path),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        _ => {
            let message = format!("another program uses {}", path.display());
            Err(Error::new(ErrorKind::AddrInUse, message))
        }
    }
}
