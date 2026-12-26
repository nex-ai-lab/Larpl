use super::*;
use std::{
    ffi::OsString,
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    time::Duration,
};

const POLL: Duration = Duration::from_millis(50);
const DRAIN: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Converter,
    TextureBaker,
    ShaderBaker,
}

impl Tool {
    pub fn file_name(self, names: &NativeNames) -> &'static str {
        match self {
            Self::Converter => names.converter,
            Self::TextureBaker => names.texture_baker,
            Self::ShaderBaker => names.shader_baker,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCommand {
    pub tool: Tool,
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub working_dir: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolStream {
    Stdout,
    Stderr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolExit {
    pub code: Option<i32>,
}

impl ToolExit {
    pub fn success(self) -> bool {
        self.code == Some(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetupCancelled;

impl std::fmt::Display for SetupCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Setup was cancelled. Finished work is kept, so it continues from here.")
    }
}

impl std::error::Error for SetupCancelled {}

pub trait ToolRunner {
    fn run(
        &self,
        command: &ToolCommand,
        cancel: &AtomicBool,
        on_line: &mut dyn FnMut(ToolStream, &str),
    ) -> Result<ToolExit>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessRunner;

fn forward_lines(
    pipe: impl Read + Send + 'static,
    stream: ToolStream,
    sender: mpsc::Sender<(ToolStream, String)>,
) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut line = Vec::new();
        while reader
            .read_until(b'\n', &mut line)
            .is_ok_and(|read| read > 0)
        {
            let text = String::from_utf8_lossy(&line).trim_end().to_owned();
            if sender.send((stream, text)).is_err() {
                break;
            }
            line.clear();
        }
    });
}

fn spawn(command: &ToolCommand) -> Result<Child> {
    let mut process = Command::new(&command.program);
    process
        .args(&command.args)
        .current_dir(&command.working_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, _) in std::env::vars_os() {
        if key
            .to_string_lossy()
            .to_ascii_uppercase()
            .starts_with("LARP_")
        {
            process.env_remove(key);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        process.creation_flags(windows::Win32::System::Threading::CREATE_NO_WINDOW.0);
    }
    process
        .spawn()
        .with_context(|| format!("Cannot start {}", command.program.display()))
}

impl ToolRunner for ProcessRunner {
    fn run(
        &self,
        command: &ToolCommand,
        cancel: &AtomicBool,
        on_line: &mut dyn FnMut(ToolStream, &str),
    ) -> Result<ToolExit> {
        if cancel.load(Ordering::Relaxed) {
            return Err(SetupCancelled.into());
        }
        let mut child = SupervisedChild::own(spawn(command)?)?;
        let (sender, lines) = mpsc::channel();
        forward_lines(
            child.process.stdout.take().context("tool output")?,
            ToolStream::Stdout,
            sender.clone(),
        );
        forward_lines(
            child.process.stderr.take().context("tool errors")?,
            ToolStream::Stderr,
            sender,
        );
        let exit = loop {
            if cancel.load(Ordering::Relaxed) {
                child.stop();
                break Err(SetupCancelled.into());
            }
            match lines.recv_timeout(POLL) {
                Ok((stream, line)) => on_line(stream, &line),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => std::thread::sleep(POLL),
            }
            if let Some(status) = child.process.try_wait()? {
                break Ok(ToolExit {
                    code: status.code(),
                });
            }
        };
        while let Ok((stream, line)) = lines.recv_timeout(DRAIN) {
            on_line(stream, &line);
        }
        exit
    }
}

struct SupervisedChild {
    process: Child,
    #[cfg(windows)]
    job: std::os::windows::io::OwnedHandle,
}

impl SupervisedChild {
    #[cfg(not(windows))]
    fn own(process: Child) -> Result<Self> {
        Ok(Self { process })
    }

    #[cfg(windows)]
    fn own(mut process: Child) -> Result<Self> {
        match kill_on_close_job(&process) {
            Ok(job) => Ok(Self { process, job }),
            Err(error) => {
                let _ = process.kill();
                let _ = process.wait();
                Err(error).context("Cannot supervise the setup tool")
            }
        }
    }

    fn stop(&mut self) {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows::Win32::{Foundation::HANDLE, System::JobObjects::TerminateJobObject};
            let _ = unsafe { TerminateJobObject(HANDLE(self.job.as_raw_handle()), 1) };
        }
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Drop for SupervisedChild {
    fn drop(&mut self) {
        if !matches!(self.process.try_wait(), Ok(Some(_))) {
            self.stop();
        }
    }
}

#[cfg(windows)]
fn kill_on_close_job(process: &Child) -> Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::{Foundation::HANDLE, System::JobObjects::*};
    unsafe {
        let job = OwnedHandle::from_raw_handle(CreateJobObjectW(None, None)?.0);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of_val(&limits) as u32,
        )?;
        AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(process.as_raw_handle()))?;
        Ok(job)
    }
}
