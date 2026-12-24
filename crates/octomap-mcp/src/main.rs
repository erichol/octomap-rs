//! `octomap-mcp`: a Model Context Protocol server for 3D spatial debugging of ROS 2 `.mcap`
//! recordings. It speaks MCP (JSON-RPC 2.0) on stdin/stdout; logs go to stderr.

// stdout is reserved for protocol frames: a stray print would corrupt the stream.
#![deny(clippy::print_stdout)]
#![forbid(unsafe_code)]

mod args;
mod protocol;
mod render_rrd;
mod spatial;
mod state;
mod tools;
mod window;

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

/// Server limits and permissions, from the command line.
#[derive(Clone, Debug)]
pub struct Config {
    pub max_windows: usize,
    pub max_points: usize,
    pub max_frames: usize,
    /// If non-empty, bags may only be read from (and `.rrd` files written to) these directories.
    pub allowed_dirs: Vec<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_windows: 4,
            max_points: 5_000_000,
            max_frames: 2_000,
            allowed_dirs: Vec::new(),
        }
    }
}

/// Logs one line to stderr (never stdout).
pub fn log(msg: &str) {
    let _ = writeln!(std::io::stderr().lock(), "[octomap-mcp] {msg}");
}

const USAGE: &str = "\
octomap-mcp: MCP server for 3D spatial debugging of ROS 2 .mcap recordings

USAGE:
    octomap-mcp [OPTIONS]                 serve MCP over stdio (start it from an MCP client)
    octomap-mcp --write-demo-bag <PATH>   write a synthetic drone-flight .mcap and exit

OPTIONS:
    --max-windows <N>   voxel windows kept in memory, least recently used evicted (default 4)
    --max-points <N>    most points per window; larger windows are downsampled (default 5000000)
    --max-frames <N>    most frames per window (default 2000)
    --allow-dir <DIR>   only read bags from / write .rrd files to DIR (repeatable)
    --demo-no-tf        with --write-demo-bag: leave out /tf and /tf_static
    -h, --help          show this help
    -V, --version       show the version
";

fn parse_args() -> Result<(Config, Option<(PathBuf, bool)>), String> {
    let mut cfg = Config::default();
    let mut demo: Option<PathBuf> = None;
    let mut demo_no_tf = false;
    let mut it = std::env::args().skip(1);
    let num = |it: &mut dyn Iterator<Item = String>, flag: &str| -> Result<usize, String> {
        it.next()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("{flag} needs a positive integer"))
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--max-windows" => cfg.max_windows = num(&mut it, &a)?,
            "--max-points" => cfg.max_points = num(&mut it, &a)?,
            "--max-frames" => cfg.max_frames = num(&mut it, &a)?,
            "--allow-dir" => {
                let d = it.next().ok_or("--allow-dir needs a directory")?;
                let p = PathBuf::from(&d)
                    .canonicalize()
                    .map_err(|_| format!("--allow-dir {d}: no such directory"))?;
                cfg.allowed_dirs.push(p);
            }
            "--write-demo-bag" => {
                demo = Some(it.next().ok_or("--write-demo-bag needs a path")?.into())
            }
            "--demo-no-tf" => demo_no_tf = true,
            "-h" | "--help" => return Err(String::new()),
            "-V" | "--version" => return Err(format!("octomap-mcp {}", env!("CARGO_PKG_VERSION"))),
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok((cfg, demo.map(|p| (p, demo_no_tf))))
}

fn write_demo(path: &PathBuf, no_tf: bool) -> std::io::Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let opts = octomap_mcap::demo::DemoOptions {
        with_tf: !no_tf,
        ..Default::default()
    };
    octomap_mcap::demo::write_demo_bag(f, &opts)?
        .into_inner()
        .map_err(|e| e.into_error())?;
    Ok(())
}

fn main() -> ExitCode {
    let (cfg, demo) = match parse_args() {
        Ok(v) => v,
        Err(msg) if msg.is_empty() => {
            let _ = write!(std::io::stderr(), "{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(msg) if msg.starts_with("octomap-mcp ") => {
            log(&msg);
            return ExitCode::SUCCESS;
        }
        Err(msg) => {
            log(&format!("error: {msg}\n\n{USAGE}"));
            return ExitCode::from(2);
        }
    };
    if let Some((path, no_tf)) = demo {
        return match write_demo(&path, no_tf) {
            Ok(()) => {
                log(&format!("wrote demo bag {}", path.display()));
                ExitCode::SUCCESS
            }
            Err(e) => {
                log(&format!("error writing {}: {e}", path.display()));
                ExitCode::FAILURE
            }
        };
    }
    log(&format!(
        "v{} ready on stdio (rerun export: {}, max {} windows, {} points/window)",
        env!("CARGO_PKG_VERSION"),
        if cfg!(feature = "rerun") { "on" } else { "off" },
        cfg.max_windows,
        cfg.max_points
    ));
    let mut server = protocol::Server::new(cfg);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    match server.serve(stdin.lock(), stdout.lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            log(&format!("stdio error: {e}"));
            ExitCode::FAILURE
        }
    }
}
