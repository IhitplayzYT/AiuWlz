use chrono::{DateTime, SecondsFormat, Utc};
use std::collections::HashMap;
use std::fmt;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Success,
    Warn,
    Error,
}

impl LogLevel{

    pub fn urgency(&self) -> usize{
        match self{
            LogLevel::Trace | LogLevel::Info => 0,
            LogLevel::Debug => 1,
            LogLevel::Success => 2,
            LogLevel::Warn => 3,
            LogLevel::Error => 4
        }
    }

}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Trace => "TRACE",
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Success => "SUCCESS",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        })
    }
}

pub type LogType = LogLevel;

#[derive(Clone, Debug)]
pub struct LogRecord {
    pub timestamp: DateTime<Utc>,
    pub level: LogLevel,
    pub target: Option<String>,
    pub message: String,
    pub metadata: HashMap<String, String>,
}

pub trait LogFormatter: Send + Sync { fn format(&self, record: &LogRecord) -> String; }

/// Default formatter
#[derive(Clone, Debug, Default)]
pub struct TextFormatter;

impl LogFormatter for TextFormatter {
    fn format(&self, record: &LogRecord) -> String {
        // [TIMESTAMP]: [MESSAGE] k=v ...
        let ts = record.timestamp.to_rfc3339_opts(SecondsFormat::Millis, true);
        let mut line = format!("{ts} {}", record.level);
        if let Some(target) = &record.target {
            line.push_str(" [");
            line.push_str(target);
            line.push(']');
        }
        line.push_str(": ");
        line.push_str(&record.message);
        if !record.metadata.is_empty() {
            let mut fields: Vec<_> = record.metadata.iter().collect();
            fields.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (key, value) in fields {
                line = line + key + "=" + &format!("{:?}", value);
            }
        }
        line += "\n";
        line
    }
}

/// Output sink for logger impls
pub trait LogSink: Send {
    fn write(&mut self, bytes: &[u8]) -> io::Result<()>;
    fn flush(&mut self) -> io::Result<()>;
}

pub trait Log {
    fn log(&mut self, level: LogLevel, message: &str) -> Result<(), LogError>;
    fn trace(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Trace, message)}
    fn debug(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Debug, message)}
    fn info(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Info, message)}
    fn success(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Success, message)}
    fn warn(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Warn, message)}
    fn error(&mut self, message: &str) -> Result<(), LogError> {self.log(LogLevel::Error, message)}
}

pub struct WriterSink<W: Write + Send> {
    writer: W,
}

impl<W: Write + Send> WriterSink<W> {
    pub fn new(writer: W) -> Self {Self { writer }}
}

impl<W: Write + Send> LogSink for WriterSink<W> {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() {
            let n = self.writer.write(bytes)?;
            if n == 0 { return Err(io::Error::new(io::ErrorKind::WriteZero,"Failed to write record")); }
            bytes = &bytes[n..]; // rem
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {self.writer.flush()}
}


#[derive(Clone, Debug)]
pub enum OutputStream {
    Stdout,
    Stderr,
    File(PathBuf),
    #[cfg(unix)]
    FD(std::os::fd::RawFd),
}

impl OutputStream {
    fn open(self) -> io::Result<Box<dyn LogSink>> {
        match self {
            Self::Stdout => Ok(Box::new(WriterSink::new(io::stdout()))),
            Self::Stderr => Ok(Box::new(WriterSink::new(io::stderr()))),
            Self::File(path) => { Ok(Box::new(WriterSink::new( OpenOptions::new().create(true).append(true).open(path)?))) }
            #[cfg(unix)]
            Self::FD(fd) => {
                if fd < 0 { return Err(io::Error::new(io::ErrorKind::InvalidInput,"Inavlid FD")); }
                Ok(Box::new(FdSink(fd)))
            }
        }
    }
}

#[cfg(unix)]
struct FdSink(std::os::fd::RawFd);

#[cfg(unix)]
impl LogSink for FdSink {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() {
            let res = unsafe { libc::write(self.0, bytes.as_ptr().cast(), bytes.len()) };
            if res < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {continue;}
                return Err(err);
            }
            if res == 0 { return Err(io::Error::new(io::ErrorKind::WriteZero,"Failed to write record")); }
            bytes = &bytes[res as usize..];
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {Ok(())}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushPolicy {
    Immediate,
    EveryRecords(usize), // Flush after n records queued
    BufferBytes(usize), // Flush after n bytes queued
}

impl Default for FlushPolicy {fn default() -> Self {Self::Immediate}}

#[derive(Debug)]
pub enum LogError {
    Io(io::Error),
    InvalidFlushPolicy(&'static str),
}

impl fmt::Display for LogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "logging output failed: {error}"),
            Self::InvalidFlushPolicy(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for LogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidFlushPolicy(_) => None,
        }
    }
}
impl From<io::Error> for LogError {fn from(error: io::Error) -> Self {Self::Io(error)}}

pub struct Logger {
    sink: Box<dyn LogSink>,
    formatter: Box<dyn LogFormatter>,
    metadata: HashMap<String, String>,
    target: Option<String>,
    min_level: LogLevel,
    flush_policy: FlushPolicy,
    buffer: Vec<u8>,
    buffered_records: usize,
}

impl Logger {
    pub fn new(output: OutputStream) -> io::Result<Self> {Self::with_boxed_sink(output.open()?)}

    pub fn with_sink(sink: impl LogSink + 'static) -> io::Result<Self> {Self::with_boxed_sink(Box::new(sink))}
    fn with_boxed_sink(sink: Box<dyn LogSink>) -> io::Result<Self> {Ok(Self {sink,formatter: Box::<TextFormatter>::default(),metadata: HashMap::new(),target: None,min_level: LogLevel::Trace,flush_policy: FlushPolicy::Immediate,buffer: Vec::new(),buffered_records: 0})}
    pub fn from_writer<W: Write + Send + 'static>(writer: W) -> io::Result<Self> {Self::with_sink(WriterSink::new(writer))}

    pub fn set_flush_policy(&mut self, policy: FlushPolicy) -> Result<(), LogError> {
        match policy {
            FlushPolicy::EveryRecords(0) => {return Err(LogError::InvalidFlushPolicy("record flush interval must be > 0"));},
            FlushPolicy::BufferBytes(0) => {return Err(LogError::InvalidFlushPolicy("buffer size must be > 0"));}
            _ => {}
        }
        self.flush_policy = policy;
        Ok(())
    }

    pub fn set_formatter(&mut self, formatter: impl LogFormatter + 'static) {self.formatter = Box::new(formatter);}
    pub fn set_min_level(&mut self, level: LogLevel) {self.min_level = level;}
    pub fn set_target(&mut self, target: impl Into<String>) {self.target = Some(target.into());}
    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {self.metadata.insert(key.into(), value.into());}
    pub fn remove_metadata(&mut self, key: &str) -> Option<String> {self.metadata.remove(key)}

    pub fn log(&mut self, level: LogLevel, message: impl Into<String>) -> Result<(), LogError> {
        if level < self.min_level {return Ok(());}
        let record = LogRecord {timestamp: Utc::now(),level,target: self.target.clone(),message: message.into(),metadata: self.metadata.clone()};
        self.buffer.extend_from_slice(self.formatter.format(&record).as_bytes());
        self.buffered_records += 1;
        let should_flush = match self.flush_policy {
            FlushPolicy::Immediate => true,
            FlushPolicy::EveryRecords(count) => self.buffered_records >= count,
            FlushPolicy::BufferBytes(size) => self.buffer.len() >= size,
        };
        if should_flush {self.flush()?;}
        Ok(())
    }

    pub fn trace(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Trace, message)}
    pub fn debug(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Debug, message)}
    pub fn info(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Info, message)}
    pub fn success(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Success, message)}
    pub fn warn(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Warn, message)}
    pub fn error(&mut self, message: impl Into<String>) -> Result<(), LogError> {self.log(LogLevel::Error, message)}

    pub fn flush(&mut self) -> Result<(), LogError> {
        if !self.buffer.is_empty() {
            self.sink.write(&self.buffer)?;
            self.buffer.clear();
        }
        self.buffered_records = 0;
        self.sink.flush()?;
        Ok(())
    }
}

impl Log for Logger {fn log(&mut self, level: LogLevel, message: &str) -> Result<(), LogError> {Logger::log(self, level, message)}}
impl Drop for Logger {fn drop(&mut self) {let _ = self.flush();}}