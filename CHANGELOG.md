# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] - 2026-12-18

### Changed

- Releases are now checked and published to crates.io by GitHub Actions when a version tag is pushed.

## [0.1.2] - 2026-12-18

### Changed

- README links to the crates.io page and the docs.rs documentation, with badges.

## [0.1.1] - 2026-12-18

First release on crates.io.

### Changed

- API documentation, CLI help, and error messages are now in English.
- README rewritten with a quick start and the known limitations.
- The minimum supported Rust version is now 1.91, as required by `tract` 0.23.

## [0.1.0] - 2026-12-06

### Added

- Pure-Rust port of ChessTal: board detection, piece recognition with an embedded
  CNN (run by `tract`), and FEN output, as a library and a `chesstal` CLI.
