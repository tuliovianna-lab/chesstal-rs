# ChessTal: chess image to FEN in Rust

[![crates.io](https://img.shields.io/crates/v/chesstal.svg)](https://crates.io/crates/chesstal)
[![docs.rs](https://img.shields.io/docsrs/chesstal)](https://docs.rs/chesstal)
[![License: MIT](https://img.shields.io/crates/l/chesstal.svg)](https://github.com/tuliovianna-lab/chesstal-rs/blob/main/LICENSE)

> 🇧🇷 Leia em português: [LEIAME.md](https://github.com/tuliovianna-lab/chesstal-rs/blob/main/LEIAME.md)

**Convert a chess diagram or screenshot to FEN.** ChessTal finds the chessboard in an image (printed diagrams from books
and PDFs, screenshots from chess.com or Lichess, social-media posts), recognizes the pieces and returns the position as a
FEN string. Think of it as OCR for chess diagrams.

- **Pure Rust:** no OpenCV, no ONNX Runtime, no Python and no DLL to ship.
- **Model included:** the neural network (CNN) is embedded in the crate, so it works offline.
- **Finds the board by itself**, even inside a screenshot with banners and text.
- **Library and command-line tool**, published on [crates.io](https://crates.io/crates/chesstal) with API docs on
  [docs.rs](https://docs.rs/chesstal).

```bash
cargo add chesstal --no-default-features   # as a library
cargo install chesstal                     # as a command-line tool
chesstal scan diagram.png
```

This is the Rust port of [ChessTal](https://github.com/tuliovianna-lab/chesstal) (Python), with the same CNN and the same
vision pipeline.

## Limitations

- It reads flat, 2D boards. Photos of a physical board taken at an angle are not supported.
- The board is read with White at the bottom (top-left square = a8).
- An image does not show the side to move, castling rights or en passant: set them through `FenFields` or the CLI options.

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
├── .github/workflows/
│   └── release.yml       # Checks the crate and publishes it to crates.io when a version tag is pushed
├── Cargo.toml            # Package manifest (library + optional CLI behind the `cli` feature)
├── CHANGELOG.md          # Release notes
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

Requires Rust 1.91+ (`rustup` stable).

```bash
cargo build --release
```

To install the CLI from crates.io instead: `cargo install chesstal`.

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
chesstal = { version = "0.1", default-features = false }
```

`default-features = false` leaves the CLI (and `clap`) out.

```rust
let recognizer = chesstal::PieceRecognizer::new()?;   // load once, reuse
let scan = chesstal::scan_path("diagram.png", &recognizer)?;
println!("{}", scan.fen(&chesstal::FenFields::default()));
// scan.squares: the 64 squares from a8 to h1; scan.grid / scan.level / scan.score for diagnostics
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

### Releasing

1. Update the version in `Cargo.toml` and `Cargo.lock`, and add an entry to `CHANGELOG.md`.
2. Push `main`, then push the matching tag: `git tag -a v0.1.3 -m "v0.1.3"` and `git push origin v0.1.3`.

The tag starts `.github/workflows/release.yml`, which runs the checks and publishes to crates.io. A published version
cannot be deleted, only yanked. To run the checks without publishing, start the workflow by hand from the Actions tab.

## License

MIT — see [LICENSE](LICENSE). A tribute to world champion Mikhail Tal.
