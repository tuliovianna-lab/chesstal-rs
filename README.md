# ChessTal (Rust) — chess diagram → FEN

> 🇧🇷 Leia em português: [LEIAME.md](LEIAME.md)

Recognizes a chess board in an image (printed diagrams, screenshots, social-media posts) and returns the position as a
FEN string. This is the **pure-Rust port** of [ChessTal](https://github.com/tuliovianna-lab/chesstal) (Python): same CNN,
same vision pipeline, no OpenCV, no TensorFlow, no DLL — a single executable with the model embedded.

It is meant to be used as a **library** (e.g. by [cbvault](https://github.com/itshak/cbvault)) and also ships a small
**CLI**.

The embedded model is also published on Hugging Face: [tuliovianna/chess-diagram-to-fen](https://huggingface.co/tuliovianna/chess-diagram-to-fen)
(ONNX file, class list and a detailed model card with architecture, training data and per-class accuracy).

## Status

Validated against the Python implementation:

| Check | Result |
|---|---|
| 1,456 validation tiles (`local/dataset/val`) | **99.66 %** accuracy — same as Python |
| 12 test boards (diagrams, screenshots, social posts) | **Identical grid lines and FEN** for all 12 |
| Inference, one board (64 squares, 8 threads) | ~50 ms (Python + ONNX Runtime: ~43 ms) |
| Full scan of a cropped board | ~55–70 ms (Python: ~110–220 ms) |
| Full scan with scene search (board inside a screenshot) | ~250–400 ms (Python: ~780–1,500 ms) |

## Project layout

```
chesstal-rs/
├── Cargo.toml            # Package manifest (library + optional CLI behind the `cli` feature)
├── models/
│   ├── modelo_cnn.onnx   # The CNN, exported by ChessTal's train/export_onnx.py (embedded at build time)
│   └── classes_cnn.json  # Class names, in the model's output order (embedded at build time)
├── src/
│   ├── lib.rs            # Public API: scan_path / scan_image / Scan
│   ├── imaging.rs        # Gray conversion, crop, INTER_AREA and INTER_LANCZOS4 resizes (OpenCV-compatible)
│   ├── board_finder.rs   # Level 2: finds the board inside a busy scene (k-means + checkerboard matched filter)
│   ├── slicer.rs         # Level 1: gradient comb fit; picks the grid and cuts the 64 squares
│   ├── recognizer.rs     # Runs the CNN with tract (pure-Rust ONNX engine), in parallel batches
│   ├── fen.rs            # Builds the FEN string
│   └── main.rs           # The `chesstal` CLI
├── examples/
│   └── bench_infer.rs    # Inference-only benchmark by thread count
└── local/                # (git-ignored) private test images and outputs
```

## How it works

1. **Upscale** small images (longest side < 640 px) with Lanczos.
2. **Level 1 — gradient comb fit:** fits 9 equidistant lines to the color-gradient profile, assuming the board fills the
   frame.
3. **Checker score:** compares the background colors of light and dark squares. If the grid does not look like a
   checkerboard (score < 1.0), go to level 2.
4. **Level 2 — scene search:** finds the two square colors (k-means), runs a checkerboard matched filter to get the
   approximate cell size and position, then refines the grid by maximizing the alternation. Adopted only if the score
   improves.
5. **Recognition:** each square → 64×64 grayscale → CNN (13 classes: 12 pieces + empty).
6. **FEN:** the 64 classes become the position string.

## Building

Requires Rust 1.88+ (`rustup` stable).

```bash
cargo build --release
```

The executable is `target/release/chesstal` (`chesstal.exe` on Windows). It has no runtime dependencies.

## Using the CLI

```bash
# One or more images, or folders
chesstal scan diagram.png
chesstal scan "screenshots/" --turn b --castling KQkq

# JSON output (one line per image) with grid lines, level used and time
chesstal scan diagram.png --json

# CNN accuracy on a folder of labelled tiles (one subfolder per class)
chesstal eval path/to/dataset/val
```

## Using the library

```toml
[dependencies]
chesstal = { git = "https://github.com/tuliovianna-lab/chesstal-rs", default-features = false }
```

`default-features = false` leaves the CLI (and `clap`) out.

```rust
let recognizer = chesstal::PieceRecognizer::new()?;   // load once, reuse
let scan = chesstal::scan_path("diagram.png", &recognizer)?;
println!("{}", scan.fen(&chesstal::FenFields::default()));
// scan.squares: [Option<char>; 64] from a8 to h1; scan.grid / scan.level / scan.score for diagnostics
```

`PieceRecognizer::with_threads(n)` sets how many cores inference uses. Threads are scoped per call — no global pool,
so it does not interfere with the caller's `rayon`.

## Updating the model

The model comes from the Python project. After retraining there (`train/train_cnn.py` exports the ONNX automatically),
copy `src/chesstal/models/modelo_cnn.onnx` and `classes_cnn.json` into `models/` and rebuild.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example bench_infer
```

## License

MIT — see [LICENSE](LICENSE). A tribute to world champion Mikhail Tal.
