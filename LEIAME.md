# ChessTal (Rust) — diagrama de xadrez → FEN

[![crates.io](https://img.shields.io/crates/v/chesstal.svg)](https://crates.io/crates/chesstal)
[![docs.rs](https://img.shields.io/docsrs/chesstal)](https://docs.rs/chesstal)
[![License: MIT](https://img.shields.io/crates/l/chesstal.svg)](https://github.com/tuliovianna-lab/chesstal-rs/blob/main/LICENSE)

> 🇺🇸 Read in English: [README.md](README.md)

Reconhece o tabuleiro de xadrez numa imagem (diagramas impressos, prints de tela, posts de redes sociais) e devolve a
posição em FEN (a notação textual de uma posição). É o **porte em Rust puro** do
[ChessTal](https://github.com/tuliovianna-lab/chesstal) (Python): a mesma rede neural e o mesmo pipeline de visão, mas
sem OpenCV, sem TensorFlow e sem DLL. O resultado é um executável único, com o modelo embutido.

Foi feito para ser usado como **biblioteca** (por exemplo, pelo [cbvault](https://github.com/itshak/cbvault)) e também
traz uma pequena **CLI** (programa de linha de comando).

O modelo embutido também está publicado no Hugging Face (a principal plataforma de modelos de IA abertos):
[tuliovianna/chess-diagram-to-fen](https://huggingface.co/tuliovianna/chess-diagram-to-fen), com o arquivo ONNX, a lista de classes e um
*model card* detalhado em inglês (arquitetura, dados de treino, acurácia por classe).

A biblioteca está publicada no [crates.io](https://crates.io/crates/chesstal) (o repositório oficial de pacotes do Rust),
com a documentação da API no [docs.rs](https://docs.rs/chesstal).

## Limitações

- Lê tabuleiros planos, em 2D. Fotos de um tabuleiro físico, tiradas em ângulo, não são suportadas.
- O tabuleiro é lido com as brancas embaixo (a casa de cima, à esquerda, é a8).
- A imagem não mostra de quem é a vez, os roques nem o en passant: informe-os pelo `FenFields` ou pelas opções da CLI.

## Situação

Validado contra a versão Python:

| Teste | Resultado |
|---|---|
| 1.456 casas de validação (`local/dataset/val`) | **99,66%** de acurácia, igual ao Python |
| 12 tabuleiros de teste (diagramas, prints, posts) | **Grade e FEN idênticos** nos 12 |
| Inferência de um tabuleiro (64 casas, 8 threads) | ~50 ms (Python + ONNX Runtime: ~43 ms) |
| Escaneamento completo de tabuleiro recortado | ~55–70 ms (Python: ~110–220 ms) |
| Escaneamento com busca na cena (tabuleiro dentro de um print) | ~250–400 ms (Python: ~780–1.500 ms) |

## Estrutura de pastas

```
chesstal-rs/
├── .github/workflows/
│   └── release.yml       # Testa e publica no crates.io quando uma tag de versão é enviada
├── Cargo.toml            # Manifesto do pacote (biblioteca + CLI opcional, na feature `cli`)
├── CHANGELOG.md          # Notas de cada versão (em inglês)
├── models/
│   ├── modelo_cnn.onnx   # A CNN, exportada pelo train/export_onnx.py do ChessTal (embutida na compilação)
│   └── classes_cnn.json  # Nomes das classes, na ordem das saídas do modelo (embutido na compilação)
├── src/
│   ├── lib.rs            # API pública: scan_path / scan_image / Scan
│   ├── imaging.rs        # Cinza, recorte e redimensionamentos INTER_AREA e INTER_LANCZOS4 (compatíveis com o OpenCV)
│   ├── board_finder.rs   # Nível 2: acha o tabuleiro numa cena poluída (k-means + filtro casado de xadrez)
│   ├── slicer.rs         # Nível 1: pente ajustado ao gradiente; escolhe a grade e recorta as 64 casas
│   ├── recognizer.rs     # Roda a CNN no tract (motor ONNX em Rust puro), em lotes paralelos
│   ├── fen.rs            # Monta o FEN
│   └── main.rs           # A CLI `chesstal`
├── examples/
│   └── bench_infer.rs    # Mede só a inferência, por número de threads
└── local/                # (ignorada pelo git) imagens de teste e saídas privadas
```

## Como funciona

1. **Amplia** imagens pequenas (lado maior < 640 px) com Lanczos.
2. **Nível 1 — pente por gradiente:** ajusta 9 linhas equidistantes aos picos de mudança de cor, supondo que o tabuleiro
   ocupa o quadro.
3. **Score de alternância:** compara as cores de fundo das casas claras e escuras. Se a grade não parecer um tabuleiro
   (score < 1,0), passa para o nível 2.
4. **Nível 2 — busca na cena:** acha as duas cores das casas (k-means, um agrupamento de cores), aplica um filtro casado
   de xadrez para estimar o tamanho e a posição das casas e refina a grade maximizando a alternância. Só é adotado se o
   score melhorar.
5. **Reconhecimento:** cada casa vira 64×64 em cinza e passa pela CNN (13 classes: 12 peças + vazia).
6. **FEN:** as 64 classes viram a posição.

## Como compilar

Requer Rust 1.91 ou mais novo (`rustup` estável).

```bash
cargo build --release
```

Para instalar a CLI direto do crates.io: `cargo install chesstal`.

O executável fica em `target/release/chesstal.exe` e não depende de nada para rodar.

## Como usar a CLI

```bash
# Uma ou mais imagens, ou pastas
chesstal scan diagrama.png
chesstal scan "prints/" --turn b --castling KQkq

# Saída em JSON (uma linha por imagem), com a grade, o nível usado e o tempo
chesstal scan diagrama.png --json

# Acurácia da CNN numa pasta de casas rotuladas (uma subpasta por classe)
chesstal eval caminho/do/dataset/val
```

## Como usar a biblioteca

```toml
[dependencies]
chesstal = { version = "0.1", default-features = false }
```

O `default-features = false` deixa a CLI (e o `clap`) de fora.

```rust
let recognizer = chesstal::PieceRecognizer::new()?;   // carregue uma vez e reutilize
let scan = chesstal::scan_path("diagrama.png", &recognizer)?;
println!("{}", scan.fen(&chesstal::FenFields::default()));
// scan.squares: as 64 casas de a8 a h1; scan.grid / scan.level / scan.score para diagnóstico
```

O `PieceRecognizer::with_threads(n)` define quantos núcleos a inferência usa. As threads existem só durante cada chamada,
sem pool global, então não interferem no `rayon` de quem usa a biblioteca.

## Como atualizar o modelo

O modelo vem do projeto Python. Depois de retreinar lá (o `train/train_cnn.py` já exporta o ONNX sozinho), copie
`src/chesstal/models/modelo_cnn.onnx` e `classes_cnn.json` para `models/` e recompile.

## Desenvolvimento

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example bench_infer
```

### Como publicar uma versão

1. Suba a versão no `Cargo.toml` e no `Cargo.lock` e acrescente uma entrada no `CHANGELOG.md`.
2. Envie a `main` e depois a tag correspondente: `git tag -a v0.1.3 -m "v0.1.3"` e `git push origin v0.1.3`.

A tag dispara o `.github/workflows/release.yml`, que roda os testes e publica no crates.io. Uma versão publicada não
pode ser apagada, só marcada como "yanked" (desaconselhada para projetos novos). Para rodar os testes sem publicar,
inicie o workflow à mão na aba Actions.

## Licença

MIT. Veja [LICENSE](LICENSE). Homenagem ao campeão mundial Mikhail Tal.
