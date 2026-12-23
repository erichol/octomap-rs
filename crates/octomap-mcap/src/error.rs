use std::fmt;

/// Error type for MCAP, CDR and TF decoding.
#[derive(Debug)]
pub enum Error {
    /// I/O error while reading the file.
    Io(std::io::Error),
    /// The file is not a valid MCAP file or a record is malformed.
    Format(String),
    /// A message payload could not be decoded.
    Decode(String),
    /// A requested topic, channel or frame does not exist.
    NotFound(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(m) => write!(f, "invalid MCAP: {m}"),
            Error::Decode(m) => write!(f, "decode error: {m}"),
            Error::NotFound(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub(crate) fn format_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Format(msg.into()))
}

pub(crate) fn decode_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Decode(msg.into()))
}
