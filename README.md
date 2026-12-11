<p align="center"><b>Español</b> · <a href="README.en.md">English</a></p>

<img src="docs/hero.webp" width="100%" alt="Embedding Projector de TensorBoard mostrando una nube de embeddings en 3D">

<h1 align="center">Vector Explorer</h1>

<p align="center">Extrae los embeddings del vocabulario completo de un modelo de lenguaje y explóralos en 3D con TensorBoard.</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licencia-MIT-blue?style=flat-square" alt="Licencia MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch y Transformers">
  <img src="https://img.shields.io/badge/TensorBoard-Projector-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorBoard">
</p>

## Qué es

Vector Explorer es una herramienta interactiva que permite explorar y visualizar embeddings de modelos de procesamiento de lenguaje natural (NLP). La aplicación facilita la extracción de embeddings del vocabulario completo de diferentes modelos y su visualización en TensorBoard.

### Para qué sirve

| Ámbito | Usos |
|:--|:--|
| Investigación y análisis | Explorar relaciones semánticas entre palabras y conceptos, comparar modelos de embeddings y su calidad, identificar posibles sesgos, estudiar relaciones léxicas y campos semánticos. |
| Desarrollo | Elegir el modelo más adecuado para tu aplicación, analizar y mejorar representaciones vectoriales, mejorar chatbots y búsquedas semánticas. |
| Educación | Enseñar qué son los embeddings, mostrar cómo se relacionan las palabras en el espacio vectorial, experimentar con distintos modelos y generar visualizaciones para documentación y presentaciones. |

## Características

- **Extracción de embeddings** del vocabulario completo de modelos preentrenados de Hugging Face. El menú ofrece cuatro:

  | Modelo | Descripción |
  |:--|:--|
  | `sentence-transformers/all-MiniLM-L6-v2` | Ligero (80 MB), optimizado para embeddings. Es el modelo por defecto en `config/config.json`. |
  | `BAAI/bge-small-en-v1.5` | Pequeño (120 MB) con gran rendimiento. |
  | `intfloat/multilingual-e5-small` | Multilingüe pequeño (140 MB). |
  | `thenlper/gte-small` | General Text Embeddings pequeño (170 MB). |

- **Visualización interactiva** con el Embedding Projector de TensorBoard: ver los embeddings en 3D, buscar palabras concretas, analizar relaciones semánticas y explorar grupos de palabras parecidas.
- **Menú interactivo** en la terminal para extraer o visualizar sin recordar órdenes.

![Ejemplo de visualización de embeddings](src/example.PNG)

## Empezar

Requisitos: Python 3.11 o superior. Las dependencias (PyTorch, Transformers, TensorFlow y TensorBoard, entre otras) están en `requirements.txt`.

```bash
git clone https://github.com/virtuanista/vector-explorer.git
cd vector-explorer
python -m venv territory
.\territory\Scripts\activate
pip install -r requirements.txt
python main.py
```

El entorno se llama `territory` porque es donde lo buscan `lanzar_tensorboard.bat` y el arranque de TensorBoard en Windows (y la carpeta ya está en `.gitignore`). Con otro nombre, `main.py` funciona si el entorno está activado, pero `lanzar_tensorboard.bat` no lo encontrará.

En el menú eliges una opción:

- **Extraer embeddings:** extrae los embeddings del vocabulario completo del modelo seleccionado, abre TensorBoard y cierra el programa.
- **Visualizar embeddings existentes:** abre TensorBoard con los embeddings extraídos antes.
- **Salir:** cierra la aplicación.

TensorBoard abre el navegador en http://localhost:6006/#projector. En Windows también puedes lanzarlo con `lanzar_tensorboard.bat`.

## Cómo funciona

```text
main.py ──► menú (src/cli) ──► modelo de Hugging Face (src/models) ──► embeddings_output/ ──► TensorBoard (src/utils)
```

```
vector-explorer/
├── config/
│   └── config.json          # Configuración: modelo por defecto, carpeta de salida y puerto
├── embeddings_output/       # Se crea al extraer: aquí se guardan los embeddings
│   ├── metadata.tsv         # Los tokens correspondientes
│   ├── projector_config.pbtxt  # Configuración para TensorBoard
│   └── tensor.tsv           # Los vectores de embeddings
├── main.py                  # Menú principal
├── extract_embeddings.py    # Punto de entrada antiguo: no funciona con el código actual, usa main.py
├── lanzar_tensorboard.bat   # Abre TensorBoard en Windows
├── scripts/
│   └── extract_tsv.py       # Exportación a TSV desde texto (desactualizado: no funciona con el código actual)
├── src/
│   ├── cli/
│   │   └── interactive.py   # Interfaz de línea de comandos
│   ├── models/
│   │   ├── embedding_writer.py  # Escritura de embeddings
│   │   └── model_manager.py     # Gestión de modelos
│   └── utils/
│       ├── config.py        # Utilidades de configuración
│       └── tensorboard.py   # Gestión de TensorBoard
└── requirements.txt         # Dependencias del proyecto
```

### Para saber más

- Vídeo: [DotCSV - ¿Qué es Word2Vec? (YouTube)](https://youtu.be/RkYuH_K7Fx4)
- Paper original: [Word2Vec: Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)](https://arxiv.org/pdf/1301.3781)
- Wiki del proyecto: [DeepWiki](https://deepwiki.com/virtuanista/vector-explorer)
- ¿Dudas o ayuda? Podemos conectar en [LinkedIn](https://www.linkedin.com/in/virtuanista/).

## Licencia

[MIT](LICENSE) © 2025 Pepe Alvar

---

<p align="center">Hecho por <a href="https://github.com/virtuanista">Pepe Alvar</a> · <a href="https://virtuanista.github.io/">Portafolio</a> · <a href="https://virtuanista.github.io/p/vector/">Ficha del proyecto</a></p>
