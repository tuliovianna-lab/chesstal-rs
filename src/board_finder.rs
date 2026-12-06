//! Localização do tabuleiro em cenas compostas (Nível 2) e a métrica de alternância.
//!
//! Porte do `board_finder.py`. Um tabuleiro tem uma assinatura única: uma região
//! grande de duas cores sólidas que se alternam. Acham-se essas duas cores
//! (k-means), monta-se um mapa +1 / -1 / 0 e procura-se a região que mais "vibra"
//! como um xadrez (filtro casado). Depois refina-se a grade maximizando a própria
//! alternância. Tudo numa imagem reduzida (~220 px) por desempenho.

use crate::imaging::{Image, mean_std, median, resize_area, round_even, to_gray};

/// As 9 linhas horizontais e as 9 verticais da grade, em pixels.
pub type Grid = ([usize; 9], [usize; 9]);

/// Lado (em px) da imagem reduzida usada na localização.
const WORK_PX: f64 = 220.0;

/// Cor de fundo de uma casa: mediana das medianas dos 4 cantos (onde quase nunca há peça).
fn cell_background(gray: &Image, y1: usize, y2: usize, x1: usize, x2: usize) -> f64 {
    let ch = ((y2 - y1) / 5).max(1);
    let cw = ((x2 - x1) / 5).max(1);
    let corners = [
        (y1, (y1 + ch).min(y2), x1, (x1 + cw).min(x2)),
        (y1, (y1 + ch).min(y2), x2.saturating_sub(cw).max(x1), x2),
        (y2.saturating_sub(ch).max(y1), y2, x1, (x1 + cw).min(x2)),
        (y2.saturating_sub(ch).max(y1), y2, x2.saturating_sub(cw).max(x1), x2),
    ];
    let mut meds = Vec::with_capacity(4);
    for (ya, yb, xa, xb) in corners {
        let mut px: Vec<f64> = Vec::with_capacity((yb - ya) * (xb - xa));
        for y in ya..yb {
            for x in xa..xb {
                px.push(f64::from(gray.at(x, y, 0)));
            }
        }
        if !px.is_empty() {
            meds.push(median(&mut px));
        }
    }
    if meds.is_empty() { 0.0 } else { median(&mut meds) }
}

/// Quão "xadrez" é a grade: compara as cores de fundo das casas pares e ímpares.
///
/// Num tabuleiro real, um grupo é claro e o outro escuro → score alto. Numa grade
/// errada (sobre texto ou banner), os dois grupos se parecem → score baixo.
pub fn checker_score(gray: &Image, grid: &Grid) -> f64 {
    let (h_lines, v_lines) = grid;
    let mut groups: [Vec<f64>; 2] = [Vec::with_capacity(32), Vec::with_capacity(32)];
    for r in 0..8 {
        let (y1, y2) = (h_lines[r], h_lines[r + 1]);
        for f in 0..8 {
            let (x1, x2) = (v_lines[f], v_lines[f + 1]);
            if x2 <= x1 || y2 <= y1 || x2 > gray.width || y2 > gray.height {
                return 0.0;
            }
            groups[(r + f) % 2].push(cell_background(gray, y1, y2, x1, x2));
        }
    }
    let (ma, sa) = mean_std(&groups[0]);
    let (mb, sb) = mean_std(&groups[1]);
    (ma - mb).abs() / (sa + sb + 1.0)
}

/// Gerador pseudoaleatório pequeno e determinístico (SplitMix64) para o k-means++.
struct SplitMix(u64);

impl SplitMix {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn dist2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Um k-means com início k-means++: devolve (centros, rótulos, compacidade).
fn kmeans_once(points: &[[f32; 3]], k: usize, rng: &mut SplitMix) -> (Vec<[f32; 3]>, Vec<usize>, f64) {
    // Início k-means++: cada novo centro é sorteado com chance proporcional à distância².
    let mut centers = vec![points[(rng.next_f64() * points.len() as f64) as usize % points.len()]];
    let mut d2: Vec<f32> = points.iter().map(|p| dist2(p, &centers[0])).collect();
    while centers.len() < k {
        let total: f64 = d2.iter().map(|&d| f64::from(d)).sum();
        let mut target = rng.next_f64() * total;
        let mut chosen = points.len() - 1;
        for (i, &d) in d2.iter().enumerate() {
            target -= f64::from(d);
            if target <= 0.0 {
                chosen = i;
                break;
            }
        }
        centers.push(points[chosen]);
        for (d, p) in d2.iter_mut().zip(points) {
            *d = d.min(dist2(p, &centers[centers.len() - 1]));
        }
    }

    // Iterações de Lloyd (até 10, ou até os centros se moverem menos de 1,0).
    let mut labels = vec![0usize; points.len()];
    for _ in 0..10 {
        for (l, p) in labels.iter_mut().zip(points) {
            *l = (0..k).min_by(|&a, &b| dist2(p, &centers[a]).total_cmp(&dist2(p, &centers[b]))).unwrap_or(0);
        }
        let mut sums = vec![[0.0f64; 3]; k];
        let mut counts = vec![0usize; k];
        for (&l, p) in labels.iter().zip(points) {
            counts[l] += 1;
            for c in 0..3 {
                sums[l][c] += f64::from(p[c]);
            }
        }
        let mut max_shift = 0.0f32;
        for j in 0..k {
            if counts[j] == 0 {
                continue;
            }
            let n = counts[j] as f64;
            let new = [(sums[j][0] / n) as f32, (sums[j][1] / n) as f32, (sums[j][2] / n) as f32];
            max_shift = max_shift.max(dist2(&new, &centers[j]).sqrt());
            centers[j] = new;
        }
        if max_shift < 1.0 {
            break;
        }
    }
    for (l, p) in labels.iter_mut().zip(points) {
        *l = (0..k).min_by(|&a, &b| dist2(p, &centers[a]).total_cmp(&dist2(p, &centers[b]))).unwrap_or(0);
    }
    let compactness = labels.iter().zip(points).map(|(&l, p)| f64::from(dist2(p, &centers[l]))).sum();
    (centers, labels, compactness)
}

/// As 2 cores mais comuns da imagem (as casas do tabuleiro), via k-means com 4 grupos.
fn two_square_colors(img: &Image) -> ([f32; 3], [f32; 3]) {
    let points: Vec<[f32; 3]> =
        img.data.as_chunks::<3>().0.iter().map(|p| [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]).collect();
    let mut rng = SplitMix(42);
    // 3 tentativas, fica a de menor compacidade (como `attempts=3` no OpenCV).
    let (centers, labels, _) =
        (0..3).map(|_| kmeans_once(&points, 4, &mut rng)).min_by(|a, b| a.2.total_cmp(&b.2)).expect("três tentativas");
    let mut counts = [0usize; 4];
    for l in labels {
        counts[l] += 1;
    }
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
    (centers[order[0]], centers[order[1]])
}

/// Mapa +1 (cor A) / -1 (cor B) / 0 (peça, texto, fundo).
fn color_class_map(img: &Image, a: &[f32; 3], b: &[f32; 3]) -> Vec<f64> {
    const THR2: f32 = 30.0 * 30.0;
    img.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let px = [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])];
            if dist2(&px, b) < THR2 {
                -1.0
            } else if dist2(&px, a) < THR2 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Imagem integral: `s[(y)*(w+1)+x]` = soma de `m` no retângulo [0,y) × [0,x).
fn integral(m: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut s = vec![0.0; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0.0;
        for x in 0..w {
            row += m[y * w + x];
            s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + row;
        }
    }
    s
}

/// Soma do retângulo [y0, y1) × [x0, x1) pela imagem integral (limites cortados à imagem).
fn box_sum(s: &[f64], w: usize, h: usize, y0: isize, y1: isize, x0: isize, x1: isize) -> f64 {
    let cy = |v: isize| v.clamp(0, h as isize) as usize;
    let cx = |v: isize| v.clamp(0, w as isize) as usize;
    let (y0, y1, x0, x1) = (cy(y0), cy(y1), cx(x0), cx(x1));
    if y1 <= y0 || x1 <= x0 {
        return 0.0;
    }
    s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0]
}

/// |convolução| de `m` com o kernel de xadrez 2s × 2s (modo "same" do SciPy).
///
/// O kernel é feito de 4 blocos s × s de valor ±1, então a convolução sai exata
/// com 4 somas de retângulo por pixel — sem precisar de FFT.
fn checker_response(m: &[f64], w: usize, h: usize, s: usize) -> Vec<f64> {
    let si = integral(m, w, h);
    let s = s as isize;
    let mut out = vec![0.0; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            // Blocos "A" = [p, p+s) e "B" = [p-s, p) em cada eixo; mesmo tipo → +1, misto → -1.
            let aa = box_sum(&si, w, h, y, y + s, x, x + s);
            let bb = box_sum(&si, w, h, y - s, y, x - s, x);
            let ab = box_sum(&si, w, h, y, y + s, x - s, x);
            let ba = box_sum(&si, w, h, y - s, y, x, x + s);
            out[y as usize * w + x as usize] = (aa + bb - ab - ba).abs();
        }
    }
    out
}

/// Proxy rápido da alternância: reduz a região candidata a 8×8 e compara as paridades.
fn fast_cell_score(gray: &Image, ox: f64, oy: f64, s: f64) -> f64 {
    let (x0, y0) = (ox as isize, oy as isize);
    let x1 = round_even(ox + 8.0 * s) as isize;
    let y1 = round_even(oy + 8.0 * s) as isize;
    if x0 < 0 || y0 < 0 || x1 > gray.width as isize || y1 > gray.height as isize || x1 - x0 < 8 || y1 - y0 < 8 {
        return -1.0;
    }
    let crop = gray.crop(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let cells = resize_area(&crop, 8, 8);
    let mut groups: [Vec<f64>; 2] = [Vec::with_capacity(32), Vec::with_capacity(32)];
    for r in 0..8 {
        for f in 0..8 {
            groups[(r + f) % 2].push(f64::from(cells.at(f, r, 0)));
        }
    }
    let (ma, sa) = mean_std(&groups[0]);
    let (mb, sb) = mean_std(&groups[1]);
    (ma - mb).abs() / (sa + sb + 1.0)
}

/// Localiza o tabuleiro numa cena composta e devolve a grade em coordenadas da imagem.
///
/// 1. Grosseiro: filtro casado de xadrez sobre o mapa de cores → tamanho de casa e posição.
/// 2. Fino: maximiza o proxy de alternância variando origem e tamanho de casa.
pub fn locate(img: &Image) -> Option<Grid> {
    let (h0, w0) = (img.height, img.width);
    let f = (round_even(h0.max(w0) as f64 / WORK_PX) as usize).max(1);
    let small = resize_area(img, (w0 / f).max(8), (h0 / f).max(8));
    let gray = to_gray(&small);
    let (w, h) = (small.width, small.height);

    // Passo 1 — localização grosseira.
    let (ca, cb) = two_square_colors(&small);
    let m = color_class_map(&small, &ca, &cb);
    let mut coarse: Option<(f64, usize, usize, usize)> = None;
    for s in 3..=(h.min(w) / 8) {
        let resp = checker_response(&m, w, h, s);
        let integ = integral(&resp, w, h);
        let win = 8 * s;
        let (wy, wx) = (win.min(h), win.min(w));
        let (step_y, step_x) = ((wy / 10).max(1), (wx / 10).max(1));
        for y in (0..=h - wy).step_by(step_y) {
            for x in (0..=w - wx).step_by(step_x) {
                let total =
                    integ[(y + wy) * (w + 1) + x + wx] - integ[y * (w + 1) + x + wx] - integ[(y + wy) * (w + 1) + x]
                        + integ[y * (w + 1) + x];
                let density = total / (wy * wx) as f64;
                if coarse.is_none_or(|c| density > c.0) {
                    coarse = Some((density, s, x, y));
                }
            }
        }
    }
    let (_, cell, cx, cy) = coarse?;

    // Passo 2 — ajuste fino (s de 0,8 a 1,2 vezes a casa, de 0,5 em 0,5, como o np.arange).
    let start = cell as f64 * 0.8;
    let stop = cell as f64 * 1.2 + 0.5;
    let steps = ((stop - start) / 0.5).ceil() as usize;
    let margin = cell;
    let mut best: Option<(f64, usize, usize, f64)> = None;
    for k in 0..steps {
        let s = start + k as f64 * 0.5;
        for ox in cx.saturating_sub(margin)..=cx + margin {
            for oy in cy.saturating_sub(margin)..=cy + margin {
                let v = fast_cell_score(&gray, ox as f64, oy as f64, s);
                if v > 0.0 && best.is_none_or(|b| v > b.0) {
                    best = Some((v, ox, oy, s));
                }
            }
        }
    }
    let (_, ox, oy, s) = best?;

    let line = |o: usize, i: usize, max: usize| (round_even((o as f64 + i as f64 * s) * f as f64) as usize).min(max);
    let h_lines = std::array::from_fn(|i| line(oy, i, h0));
    let v_lines = std::array::from_fn(|i| line(ox, i, w0));
    Some((h_lines, v_lines))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tabuleiro sintético 8×8 com casas de `cell` px, deslocado por `off` px dentro de um fundo cinza.
    fn synthetic(cell: usize, off: usize, size: usize) -> Image {
        let mut img = Image::new(size, size, 3);
        for y in 0..size {
            for x in 0..size {
                let v = if y >= off && x >= off && y < off + 8 * cell && x < off + 8 * cell {
                    if ((y - off) / cell + (x - off) / cell).is_multiple_of(2) { 230 } else { 90 }
                } else {
                    160
                };
                for c in 0..3 {
                    img.data[(y * size + x) * 3 + c] = v;
                }
            }
        }
        img
    }

    #[test]
    fn checker_score_separates_board_from_noise() {
        let img = to_gray(&synthetic(20, 0, 160));
        let good: Grid = (std::array::from_fn(|i| i * 20), std::array::from_fn(|i| i * 20));
        let shifted: Grid = (std::array::from_fn(|i| 5 + i * 19), std::array::from_fn(|i| 5 + i * 19));
        assert!(checker_score(&img, &good) > 10.0);
        assert!(checker_score(&img, &good) > checker_score(&img, &shifted));
    }

    #[test]
    fn locate_finds_an_offset_board() {
        let img = synthetic(20, 40, 260);
        let (h, v) = locate(&img).expect("tabuleiro");
        for i in 0..9 {
            assert!((h[i] as isize - (40 + 20 * i) as isize).abs() <= 3, "{h:?}");
            assert!((v[i] as isize - (40 + 20 * i) as isize).abs() <= 3, "{v:?}");
        }
    }
}
