//! JSON lines in, JSON lines out: `scorert MODEL [--threads N] [--precise] [--max-context N] [--gpu]`.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    use std::io::{BufRead, Write};

    const USAGE: &str = "usage: scorert MODEL [--threads N] [--precise] [--max-context N] [--gpu]";
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut options = scorert::Options::default();
    while let Some(arg) = args.next() {
        let mut number = || args.next().and_then(|v| v.parse().ok());
        match arg.as_str() {
            "--precise" => options.precise = true,
            "--gpu" => options.gpu = true,
            "--threads" | "--max-context" => {
                let Some(value) = number() else {
                    eprintln!("{USAGE}");
                    return std::process::ExitCode::FAILURE;
                };
                if arg == "--threads" {
                    options.threads = value;
                } else {
                    options.max_context = value;
                }
            }
            _ if model.is_none() && !arg.starts_with('-') => model = Some(arg),
            _ => {
                eprintln!("{USAGE}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    let Some(model) = model else {
        eprintln!("{USAGE}");
        return std::process::ExitCode::FAILURE;
    };
    let mut engine = match scorert::Engine::open(std::path::Path::new(&model), options) {
        Ok(engine) => engine,
        Err(e) => {
            eprintln!("scorert: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(e) => {
                eprintln!("scorert: cannot read stdin: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        if writeln!(out, "{}", engine.run(&line)).and_then(|()| out.flush()).is_err() {
            break; // the reader went away
        }
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(target_arch = "wasm32")]
fn main() {}
