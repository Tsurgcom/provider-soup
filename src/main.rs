use std::process::ExitCode;

fn main() -> ExitCode {
    match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime.block_on(provider_soup::cli::run(std::env::args_os())),
        Err(error) => {
            eprintln!("error: could not start: {error}");
            ExitCode::FAILURE
        }
    }
}
