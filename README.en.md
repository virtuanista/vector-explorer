<p align="center"><a href="README.md">Español</a> · <b>English</b></p>

<img src="docs/hero.webp" width="100%" alt="TensorBoard Embedding Projector showing a 3D cloud of embeddings">

<h1 align="center">Vector Explorer</h1>

<p align="center">Extract the embeddings of a language model's full vocabulary and explore them in 3D with TensorBoard.</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch and Transformers">
  <img src="https://img.shields.io/badge/TensorBoard-Projector-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorBoard">
</p>

## What it is

Vector Explorer is an interactive tool for exploring and visualizing embeddings from natural language processing (NLP) models. The application makes it easy to extract embeddings for the full vocabulary of different models and visualize them in TensorBoard.

### What it is for

| Area | Uses |
|:--|:--|
| Research and analysis | Explore semantic relationships between words and concepts, compare embedding models and their quality, identify possible biases, study lexical relationships and semantic fields. |
| Development | Choose the most suitable model for your application, analyze and improve vector representations, improve chatbots and semantic search. |
| Education | Teach what embeddings are, show how words relate in vector space, experiment with different models and produce visuals for documentation and presentations. |

## Features

- **Embedding extraction** for the full vocabulary of pretrained Hugging Face models. The menu offers four:

  | Model | Description |
  |:--|:--|
  | `sentence-transformers/all-MiniLM-L6-v2` | Lightweight (80 MB), optimized for embeddings. The default model in `config/config.json`. |
  | `BAAI/bge-small-en-v1.5` | Small (120 MB) with strong performance. |
  | `intfloat/multilingual-e5-small` | Small multilingual model (140 MB). |
  | `thenlper/gte-small` | Small General Text Embeddings model (170 MB). |

- **Interactive visualization** with TensorBoard's Embedding Projector: view the embeddings in 3D, search for specific words, analyze semantic relationships and explore clusters of similar words.
- **Interactive terminal menu** to extract or visualize without remembering commands.

![Example of embedding visualization](src/example.PNG)

## Getting started

Requirements: Python 3.11 or later. The dependencies (PyTorch, Transformers, TensorFlow and TensorBoard, among others) are in `requirements.txt`.

```bash
git clone https://github.com/virtuanista/vector-explorer.git
cd vector-explorer
python -m venv territory
.\territory\Scripts\activate
pip install -r requirements.txt
python main.py
```

The environment is called `territory` because that is where `lanzar_tensorboard.bat` and the TensorBoard launcher on Windows look for it (and the folder is already in `.gitignore`). With another name, `main.py` works as long as the environment is activated, but `lanzar_tensorboard.bat` will not find it.

The menu (in Spanish) offers:

- **Extraer embeddings** (Extract embeddings): extracts the embeddings of the full vocabulary of the selected model, opens TensorBoard and exits the program.
- **Visualizar embeddings existentes** (Visualize existing embeddings): opens TensorBoard with previously extracted embeddings.
- **Salir** (Exit): closes the application.

TensorBoard opens the browser at http://localhost:6006/#projector. On Windows you can also start it with `lanzar_tensorboard.bat`.

## How it works

```text
main.py ──► menu (src/cli) ──► Hugging Face model (src/models) ──► embeddings_output/ ──► TensorBoard (src/utils)
```

```
vector-explorer/
├── config/
│   └── config.json          # Configuration: default model, output folder and port
├── embeddings_output/       # Created on extraction: the embeddings are saved here
│   ├── metadata.tsv         # The corresponding tokens
│   ├── projector_config.pbtxt  # TensorBoard configuration
│   └── tensor.tsv           # The embedding vectors
├── main.py                  # Main menu
├── extract_embeddings.py    # Old entry point: does not work with the current code, use main.py
├── lanzar_tensorboard.bat   # Opens TensorBoard on Windows
├── scripts/
│   └── extract_tsv.py       # TSV export from text (outdated: does not work with the current code)
├── src/
│   ├── cli/
│   │   └── interactive.py   # Command-line interface
│   ├── models/
│   │   ├── embedding_writer.py  # Embedding writing
│   │   └── model_manager.py     # Model management
│   └── utils/
│       ├── config.py        # Configuration utilities
│       └── tensorboard.py   # TensorBoard management
└── requirements.txt         # Project dependencies
```

### Learn more

- Video: [DotCSV - ¿Qué es Word2Vec? (YouTube, in Spanish)](https://youtu.be/RkYuH_K7Fx4)
- Original paper: [Word2Vec: Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)](https://arxiv.org/pdf/1301.3781)
- Project wiki: [DeepWiki](https://deepwiki.com/virtuanista/vector-explorer)
- Questions or need help? We can connect on [LinkedIn](https://www.linkedin.com/in/virtuanista/).

## License

[MIT](LICENSE) © 2025 Pepe Alvar

---

<p align="center">Made by <a href="https://github.com/virtuanista">Pepe Alvar</a> · <a href="https://virtuanista.github.io/en/">Portfolio</a> · <a href="https://virtuanista.github.io/en/p/vector/">Project page</a></p>
