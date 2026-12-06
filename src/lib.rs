//! # ChessTal (Rust)
//!
//! Reconhece tabuleiros de xadrez em imagens (diagramas, prints de tela, posts de
//! redes sociais) e devolve a posição em FEN. É o porte em Rust puro do
//! [ChessTal Python](https://github.com/tuliovianna-lab/chesstal): mesma CNN (em
//! ONNX, rodando no `tract`) e mesmo pipeline de visão, sem OpenCV nem TensorFlow.
//!
//! ```no_run
//! let recognizer = chesstal::PieceRecognizer::new()?;
//! let scan = chesstal::scan_path("diagrama.png", &recognizer)?;
//! println!("{}", scan.fen(&chesstal::FenFields::default()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Homenagem ao campeão mundial Mikhail Tal.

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

/// Erro ao escanear uma imagem.
#[derive(Debug)]
pub enum ScanError {
    /// A imagem não pôde ser aberta ou decodificada.
    Image(image::ImageError),
    /// O modelo falhou.
    Recognizer(RecognizerError),
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Image(e) => write!(f, "imagem: {e}"),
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

/// Resultado de um escaneamento.
#[derive(Clone, Debug)]
pub struct Scan {
    /// As 64 casas de a8 a h1 (`None` = vazia).
    pub squares: Vec<Option<char>>,
    /// A grade usada (9 linhas horizontais e 9 verticais, na imagem de trabalho).
    pub grid: Grid,
    /// O nível que achou a grade.
    pub level: Level,
    /// O score de alternância da grade.
    pub score: f64,
}

impl Scan {
    /// Só a parte de posição do FEN.
    pub fn position(&self) -> String {
        fen::position(&self.squares)
    }

    /// O FEN completo, com os campos informados.
    pub fn fen(&self, fields: &FenFields) -> String {
        fen::full(&self.squares, fields)
    }
}

/// Escaneia uma imagem já carregada.
pub fn scan_image(img: &image::DynamicImage, recognizer: &PieceRecognizer) -> Result<Scan, ScanError> {
    let board = slice_board(&Image::from_dynamic(img));
    let squares = recognizer.classify_board(&board.squares)?;
    Ok(Scan { squares, grid: board.grid, level: board.level, score: board.score })
}

/// Escaneia uma imagem do disco (PNG, JPEG ou WebP).
pub fn scan_path(path: impl AsRef<Path>, recognizer: &PieceRecognizer) -> Result<Scan, ScanError> {
    scan_image(&image::open(path)?, recognizer)
}
