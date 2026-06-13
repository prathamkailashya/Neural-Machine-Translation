# Neural Machine Translation — Seq2Seq & Attention (Hungarian → English)

A hands-on implementation of recurrence-based neural machine translation in
TensorFlow/Keras, built in two stages:

1. **Seq2Seq without attention** — encoder/decoder LSTMs trained with teacher
   forcing, then run with a separate inference encoder/decoder.
2. **Seq2Seq with Luong (multiplicative) attention** — custom `Encoder`,
   `LuongAttention`, and `Decoder` subclassed models with a manual training loop.

The notebook translates a small Hungarian–English sentence-pair dataset and
compares the two models on held-out test sentences (including longer sentences
where attention helps the most).

## Attribution

This work is **adapted from the [NLP Demystified](https://github.com/futuremojo/nlp-demystified)
"Seq2Seq and Attention" course module**. The course provides the original
walkthrough and the Hungarian–English dataset. This notebook reimplements the
models and keeps concise notes; it is published as study/practice, not as
original research. Please credit NLP Demystified if you reuse it. Academic
references are listed at the end of the notebook.

## Contents

```
Neural-Machine-Translation/
├── neural_machine_translation.ipynb   # the notebook (models, training, inference, comparison)
├── requirements.txt                   # Python dependencies
└── README.md
```

## Running it

The notebook was developed in **Google Colab** (it uses `google.colab` helpers,
GPU acceleration, and downloads the dataset / pretrained weights at runtime).
The simplest way to run it is to open it in Colab with a GPU runtime.

To run locally instead:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook neural_machine_translation.ipynb
```

Notes for local runs:
- Remove/replace the `from google.colab import ...` lines and the `drive.mount`
  / `files.download` calls (Colab-only).
- The dataset files (`hun_eng_pairs_train.txt`, `_val`, `_test`) and the
  pretrained weights come from the NLP Demystified repo — the relevant
  download cells (`!wget`/`!unzip`) are in the notebook.
- Training is GPU-bound; without a GPU, prefer loading the provided pretrained
  weights rather than training from scratch.

## Dependencies

See `requirements.txt`. Visualising the model with `plot_model` additionally
requires the Graphviz system package (e.g. `brew install graphviz` or
`apt-get install graphviz`).
# Neural-Machine-Translation
