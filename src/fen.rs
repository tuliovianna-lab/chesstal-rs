//! Geração da notação FEN (porte do `fen_generator.py`).

/// Campos do FEN além da posição: vez, roque, en passant e contadores.
#[derive(Clone, Debug)]
pub struct FenFields {
    /// De quem é a vez: `"w"` (brancas) ou `"b"` (pretas).
    pub active_color: String,
    /// Direitos de roque (`"KQkq"`, `"Kq"`, `"-"`...).
    pub castling: String,
    /// Casa de en passant (`"e3"`) ou `"-"`.
    pub en_passant: String,
    /// Meio-lances desde a última captura ou avanço de peão.
    pub halfmove: u32,
    /// Número do lance.
    pub fullmove: u32,
}

impl Default for FenFields {
    fn default() -> Self {
        Self { active_color: "w".into(), castling: "-".into(), en_passant: "-".into(), halfmove: 0, fullmove: 1 }
    }
}

/// Monta a parte de posição do FEN a partir das 64 casas, de a8 a h1.
///
/// `None` é casa vazia. Exemplo de saída: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR`.
///
/// # Panics
///
/// Se `squares` não tiver exatamente 64 casas.
pub fn position(squares: &[Option<char>]) -> String {
    assert_eq!(squares.len(), 64, "são necessárias 64 casas");
    let mut rows = Vec::with_capacity(8);
    for rank in squares.chunks(8) {
        let mut row = String::new();
        let mut empty = 0;
        for sq in rank {
            match sq {
                None => empty += 1,
                Some(p) => {
                    if empty > 0 {
                        row.push_str(&empty.to_string());
                        empty = 0;
                    }
                    row.push(*p);
                }
            }
        }
        if empty > 0 {
            row.push_str(&empty.to_string());
        }
        rows.push(row);
    }
    rows.join("/")
}

/// FEN completo: posição + vez + roque + en passant + contadores.
pub fn full(squares: &[Option<char>], fields: &FenFields) -> String {
    format!(
        "{} {} {} {} {} {}",
        position(squares),
        fields.active_color,
        fields.castling,
        fields.en_passant,
        fields.halfmove,
        fields.fullmove
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_position() {
        let mut sq = vec![None; 64];
        for (i, p) in "rnbqkbnr".chars().enumerate() {
            sq[i] = Some(p);
            sq[56 + i] = Some(p.to_ascii_uppercase());
            sq[8 + i] = Some('p');
            sq[48 + i] = Some('P');
        }
        assert_eq!(full(&sq, &FenFields::default()), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1");
    }
}
