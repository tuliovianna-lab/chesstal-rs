//! Reconhecedor de peças: a CNN do ChessTal rodando no tract (motor ONNX em Rust puro).
//!
//! O modelo (`models/modelo_cnn.onnx`) e a lista de classes vão embutidos no
//! executável, então não há arquivo para distribuir junto.

use tract_onnx::prelude::*;

use crate::imaging::{Image, resize_area, resize_lanczos4};

/// Modelo ONNX exportado pelo `train/export_onnx.py` do ChessTal Python.
static MODEL_BYTES: &[u8] = include_bytes!("../models/modelo_cnn.onnx");
/// Classes na ordem das saídas do modelo.
static CLASSES_JSON: &str = include_str!("../models/classes_cnn.json");

/// Lado (px) da casa que a CNN recebe.
pub const IMG_SIZE: usize = 64;

/// Tamanho fixo de cada lote que o modelo recebe. O `Reshape` do modelo exportado não
/// aceita lote simbólico no tract, então lotes incompletos são completados com zeros.
/// Lotes pequenos permitem rodar vários em paralelo, um por núcleo: as 64 casas de um
/// tabuleiro viram 8 lotes de 8.
pub const BATCH: usize = 8;

type Plan = Arc<TypedRunnableModel>;

/// Erro ao carregar ou rodar o modelo.
#[derive(Debug)]
pub struct RecognizerError(pub String);

impl std::fmt::Display for RecognizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "reconhecedor: {}", self.0)
    }
}

impl std::error::Error for RecognizerError {}

impl From<TractError> for RecognizerError {
    fn from(e: TractError) -> Self {
        Self(format!("{e:#}"))
    }
}

/// A CNN carregada e pronta para classificar casas. Carregue uma vez e reutilize.
pub struct PieceRecognizer {
    plan: Plan,
    classes: Vec<String>,
    threads: usize,
}

/// Converte o nome da classe (pasta do dataset) no caractere FEN (`None` = casa vazia).
pub fn class_to_fen(class: &str) -> Option<char> {
    let mut it = class.chars();
    let (color, piece) = (it.next()?, it.next()?);
    if it.next().is_some() || !matches!(color, 'w' | 'b') || !"pnbrqk".contains(piece) {
        return None; // "empty" e qualquer nome inesperado viram casa vazia
    }
    Some(if color == 'w' { piece.to_ascii_uppercase() } else { piece })
}

impl PieceRecognizer {
    /// Carrega o modelo embutido, usando todos os núcleos do processador na inferência.
    pub fn new() -> Result<Self, RecognizerError> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Self::with_threads(threads)
    }

    /// Carrega o modelo embutido com `threads` núcleos na inferência (1 = sem paralelismo).
    ///
    /// As threads são criadas a cada chamada (escopo), sem pool global: não interfere no
    /// rayon nem em outras threads de quem usa a biblioteca.
    pub fn with_threads(threads: usize) -> Result<Self, RecognizerError> {
        let threads = threads.max(1);
        let classes: Vec<String> =
            serde_json::from_str(CLASSES_JSON).map_err(|e| RecognizerError(format!("classes_cnn.json: {e}")))?;
        let model = tract_onnx::onnx().model_for_read(&mut std::io::Cursor::new(MODEL_BYTES))?;
        // Lote fixo de 64 casas de 64×64 em cinza.
        let plan = model
            .with_input_fact(0, f32::fact([BATCH, IMG_SIZE, IMG_SIZE, 1]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { plan, classes, threads })
    }

    /// As classes do modelo, na ordem das saídas.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Prepara uma casa em cinza: 64×64 (área ao reduzir, Lanczos ao ampliar) e valores de 0 a 1.
    pub fn preprocess(square: &Image, out: &mut Vec<f32>) {
        let resized = if square.width == 0 || square.height == 0 {
            Image::new(IMG_SIZE, IMG_SIZE, 1)
        } else if square.width >= IMG_SIZE && square.height >= IMG_SIZE {
            resize_area(square, IMG_SIZE, IMG_SIZE)
        } else {
            resize_lanczos4(square, IMG_SIZE, IMG_SIZE)
        };
        out.extend(resized.data.iter().map(|&v| f32::from(v) / 255.0));
    }

    /// Classifica um lote de casas em cinza e devolve o índice da classe de cada uma.
    pub fn classify_indices(&self, squares: &[Image]) -> Result<Vec<usize>, RecognizerError> {
        let chunks: Vec<&[Image]> = squares.chunks(BATCH).collect();
        if self.threads == 1 || chunks.len() == 1 {
            let mut result = Vec::with_capacity(squares.len());
            for chunk in chunks {
                result.extend(self.run_batch(chunk)?);
            }
            return Ok(result);
        }
        // Cada thread pega lotes inteiros em sequência; os resultados voltam na ordem original.
        let per_thread = chunks.len().div_ceil(self.threads);
        let parts: Vec<Result<Vec<usize>, RecognizerError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .chunks(per_thread)
                .map(|group| {
                    scope.spawn(move || {
                        let mut out = Vec::new();
                        for chunk in group {
                            out.extend(self.run_batch(chunk)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(RecognizerError("thread de inferência falhou".into()))))
                .collect()
        });
        let mut result = Vec::with_capacity(squares.len());
        for part in parts {
            result.extend(part?);
        }
        Ok(result)
    }

    /// Roda um lote de até [`BATCH`] casas (completando com zeros) e devolve o argmax de cada uma.
    fn run_batch(&self, squares: &[Image]) -> Result<Vec<usize>, RecognizerError> {
        let mut data = Vec::with_capacity(BATCH * IMG_SIZE * IMG_SIZE);
        for sq in squares {
            Self::preprocess(sq, &mut data);
        }
        data.resize(BATCH * IMG_SIZE * IMG_SIZE, 0.0);
        let input = Tensor::from_shape(&[BATCH, IMG_SIZE, IMG_SIZE, 1], &data)?;
        let out = self.plan.run(tvec!(input.into_tvalue()))?;
        let probs = out[0].to_plain_array_view::<f32>()?;
        Ok(probs
            .outer_iter()
            .take(squares.len())
            .map(|row| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i))
            .collect())
    }

    /// Classifica casas e devolve o nome da classe de cada uma (ex.: `"wq"`, `"empty"`).
    pub fn classify_names(&self, squares: &[Image]) -> Result<Vec<&str>, RecognizerError> {
        Ok(self.classify_indices(squares)?.into_iter().map(|i| self.classes[i].as_str()).collect())
    }

    /// Classifica as 64 casas (a8..h1) e devolve o caractere FEN de cada uma.
    pub fn classify_board(&self, squares: &[Image]) -> Result<Vec<Option<char>>, RecognizerError> {
        Ok(self.classify_names(squares)?.into_iter().map(class_to_fen).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_names_map_to_fen() {
        assert_eq!(class_to_fen("wq"), Some('Q'));
        assert_eq!(class_to_fen("bn"), Some('n'));
        assert_eq!(class_to_fen("empty"), None);
    }

    #[test]
    fn model_loads_and_classifies_a_blank_square_as_empty() {
        let rec = PieceRecognizer::new().expect("modelo embutido");
        assert_eq!(rec.classes().len(), 13);
        let blank = Image { width: 64, height: 64, channels: 1, data: vec![235; 64 * 64] };
        assert_eq!(rec.classify_names(&[blank]).unwrap(), vec!["empty"]);
    }
}
