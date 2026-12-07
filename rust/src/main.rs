fn main() {
    if let Err(e) = papel::cli::run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}
