//! CLI do ChessTal: escaneia diagramas e imprime o FEN.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use chesstal::{FenFields, Image, Level, PieceRecognizer, imaging::to_gray};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "chesstal", version, about = "Reconhece tabuleiros de xadrez em imagens e gera o FEN")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Escaneia uma ou mais imagens (ou pastas) e imprime o FEN de cada uma.
    Scan {
        /// Arquivos de imagem ou pastas (PNG, JPEG, WebP).
        paths: Vec<PathBuf>,
        /// De quem é a vez: w (brancas) ou b (pretas).
        #[arg(long, default_value = "w")]
        turn: String,
        /// Direitos de roque (ex.: KQkq) ou "-".
        #[arg(long, default_value = "-")]
        castling: String,
        /// Casa de en passant (ex.: e3) ou "-".
        #[arg(long, default_value = "-")]
        en_passant: String,
        /// Saída em JSON (uma linha por imagem), com a grade e o nível usado.
        #[arg(long)]
        json: bool,
    },
    /// Mede a acurácia da CNN numa pasta de casas separadas por classe (ex.: local/dataset/val).
    Eval {
        /// Pasta com uma subpasta por classe (wp, bk, empty...).
        dir: PathBuf,
    },
}

const IMAGE_EXTS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];

/// Expande pastas na lista de imagens (sem recursão), em ordem alfabética.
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
                eprintln!("erro em {}: {e}", path.display());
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
    // Lotes de 64 casas, o tamanho de um tabuleiro.
    for (chunk, labels) in squares.chunks(64).zip(truth.chunks(64)) {
        let names = recognizer.classify_names(chunk)?;
        hits += names.iter().zip(labels).filter(|(p, t)| *p == t).count();
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "casas: {} | acertos: {} | acurácia: {:.4}% | inferência: {:.2}s ({:.1} ms por tabuleiro de 64 casas)",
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
        eprintln!("erro: {e}");
        ExitCode::FAILURE
    })
}
