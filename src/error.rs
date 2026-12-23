//! Failures, with the HTTP status a client should see.

/// Why a request failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct Error {
    /// The HTTP status for the client. A provider's own status is passed on unchanged.
    pub status: u16,
    /// A short machine-readable kind, such as `invalid_request` or `rate_limited`.
    pub code: String,
    /// What went wrong and what to do, never containing a key.
    pub message: String,
    /// Seconds to wait before trying again, when the provider said.
    pub retry_after: Option<u64>,
}

impl Error {
    /// A failure with no retry time.
    pub fn new(status: u16, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
            retry_after: None,
        }
    }

    /// Whether the same request could succeed later or elsewhere.
    pub fn is_transient(&self) -> bool {
        matches!(self.status, 408 | 409 | 425 | 429 | 500..=599)
    }
}
