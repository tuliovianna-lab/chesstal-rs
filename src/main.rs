//! ChessTal CLI: scans diagrams and prints the FEN.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use chesstal::{FenFields, Image, Level, PieceRecognizer, imaging::to_gray};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "chesstal", version, about = "Recognizes chess boards in images and outputs the FEN")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scan one or more images (or folders) and print the FEN of each one.
    Scan {
        /// Image files or folders (PNG, JPEG, WebP).
        paths: Vec<PathBuf>,
        /// Side to move: w (White) or b (Black).
        #[arg(long, default_value = "w")]
        turn: String,
        /// Castling rights (e.g. KQkq) or "-".
        #[arg(long, default_value = "-")]
        castling: String,
        /// En passant square (e.g. e3) or "-".
        #[arg(long, default_value = "-")]
        en_passant: String,
        /// JSON output (one line per image), with the grid and the level used.
        #[arg(long)]
        json: bool,
    },
    /// Measure the CNN accuracy on a folder of squares sorted by class.
    Eval {
        /// Folder with one subfolder per class (wp, bk, empty...).
        dir: PathBuf,
    },
}

const IMAGE_EXTS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];

/// Expands folders into their images (not recursive), in alphabetical order.
fn collect_images(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|f| has_image_ext(f))
                .collect();
            files.sort();
            out.extend(files);
        } else {
            out.push(p.clone());
        }
    }
    out
}

fn has_image_ext(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

fn run_scan(paths: &[PathBuf], fields: &FenFields, json: bool) -> Result<bool, Box<dyn std::error::Error>> {
    let recognizer = PieceRecognizer::new()?;
    let mut all_ok = true;
    for path in collect_images(paths) {
        let start = Instant::now();
        match chesstal::scan_path(&path, &recognizer) {
            Ok(scan) => {
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                let fen = scan.fen(fields);
                if json {
                    let line = serde_json::json!({
                        "file": path.display().to_string(),
                        "fen": fen,
                        "level": match scan.level { Level::Gradient => "gradient", Level::SceneSearch => "scene" },
                        "score": scan.score,
                        "h_lines": scan.grid.0,
                        "v_lines": scan.grid.1,
                        "ms": ms,
                    });
                    println!("{line}");
                } else {
                    println!("{fen}\t{}", path.display());
                }
            }
            Err(e) => {
                all_ok = false;
                eprintln!("error in {}: {e}", path.display());
            }
        }
    }
    Ok(all_ok)
}

fn run_eval(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let recognizer = PieceRecognizer::new()?;
    let mut squares: Vec<Image> = Vec::new();
    let mut truth: Vec<String> = Vec::new();
    let mut classes: Vec<PathBuf> =
        std::fs::read_dir(dir)?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    classes.sort();
    for class_dir in classes {
        let name = class_dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        for file in collect_images(std::slice::from_ref(&class_dir)) {
            squares.push(to_gray(&Image::from_dynamic(&image::open(&file)?)));
            truth.push(name.clone());
        }
    }
    let start = Instant::now();
    let mut hits = 0usize;
    // Batches of 64 squares, the size of one board.
    for (chunk, labels) in squares.chunks(64).zip(truth.chunks(64)) {
        let names = recognizer.classify_names(chunk)?;
        hits += names.iter().zip(labels).filter(|(p, t)| *p == t).count();
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "squares: {} | correct: {} | accuracy: {:.4}% | inference: {:.2}s ({:.1} ms per 64-square board)",
        squares.len(),
        hits,
        100.0 * hits as f64 / squares.len() as f64,
        secs,
        secs * 1000.0 * 64.0 / squares.len() as f64
    );
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Scan { paths, turn, castling, en_passant, json } => {
            let fields = FenFields { active_color: turn, castling, en_passant, ..FenFields::default() };
            run_scan(&paths, &fields, json).map(|ok| if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
        }
        Command::Eval { dir } => run_eval(&dir).map(|()| ExitCode::SUCCESS),
    };
    result.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    })
}
