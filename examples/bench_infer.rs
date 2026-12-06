//! Mede só a inferência (sem pré-processamento) com 1 thread e com todos os núcleos.
use chesstal::{Image, PieceRecognizer};
use std::time::Instant;

fn main() {
    let squares: Vec<Image> =
        (0..64).map(|i| Image { width: 64, height: 64, channels: 1, data: vec![(i * 3) as u8; 4096] }).collect();
    for threads in [1, 4, 8, 16] {
        let rec = PieceRecognizer::with_threads(threads).unwrap();
        rec.classify_indices(&squares).unwrap();
        let t = Instant::now();
        for _ in 0..10 {
            rec.classify_indices(&squares).unwrap();
        }
        println!("{threads:>2} threads: {:.1} ms por tabuleiro", t.elapsed().as_secs_f64() * 100.0);
    }
}
