//! # ChessTal: chess image to FEN
//!
//! Recognizes chess boards in images (printed diagrams, screenshots, social-media
//! posts) and returns the position as FEN. This is the pure-Rust port of
//! [ChessTal (Python)](https://github.com/tuliovianna-lab/chesstal): same CNN (in
//! ONNX, run by `tract`) and same vision pipeline, without OpenCV or TensorFlow.
//!
//! ```no_run
//! let recognizer = chesstal::PieceRecognizer::new()?;
//! let scan = chesstal::scan_path("diagram.png", &recognizer)?;
//! println!("{}", scan.fen(&chesstal::FenFields::default()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A tribute to world champion Mikhail Tal.

pub mod board_finder;
pub mod fen;
pub mod imaging;
pub mod recognizer;
pub mod slicer;

pub use board_finder::Grid;
pub use fen::FenFields;
pub use imaging::Image;
pub use recognizer::{PieceRecognizer, RecognizerError};
pub use slicer::{Level, SlicedBoard, slice_board};

use std::path::Path;

/// An error while scanning an image.
#[derive(Debug)]
pub enum ScanError {
    /// The image could not be opened or decoded.
    Image(image::ImageError),
    /// The model failed.
    Recognizer(RecognizerError),
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Image(e) => write!(f, "image: {e}"),
            Self::Recognizer(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ScanError {}

impl From<image::ImageError> for ScanError {
    fn from(e: image::ImageError) -> Self {
        Self::Image(e)
    }
}

impl From<RecognizerError> for ScanError {
    fn from(e: RecognizerError) -> Self {
        Self::Recognizer(e)
    }
}

/// The result of a scan.
#[derive(Clone, Debug)]
pub struct Scan {
    /// The 64 squares from a8 to h1 (`None` = empty).
    pub squares: Vec<Option<char>>,
    /// The grid that was used (9 horizontal and 9 vertical lines, in working-image pixels).
    pub grid: Grid,
    /// The level that found the grid.
    pub level: Level,
    /// The alternation score of the grid.
    pub score: f64,
}

impl Scan {
    /// Only the piece-placement field of the FEN.
    pub fn position(&self) -> String {
        fen::position(&self.squares)
    }

    /// The complete FEN, with the given fields.
    pub fn fen(&self, fields: &FenFields) -> String {
        fen::full(&self.squares, fields)
    }
}

/// Scans an image that is already loaded.
pub fn scan_image(img: &image::DynamicImage, recognizer: &PieceRecognizer) -> Result<Scan, ScanError> {
    let board = slice_board(&Image::from_dynamic(img));
    let squares = recognizer.classify_board(&board.squares)?;
    Ok(Scan { squares, grid: board.grid, level: board.level, score: board.score })
}

/// Scans an image from disk (PNG, JPEG or WebP).
pub fn scan_path(path: impl AsRef<Path>, recognizer: &PieceRecognizer) -> Result<Scan, ScanError> {
    scan_image(&image::open(path)?, recognizer)
}
