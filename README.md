<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/svg/adyton-logo-dark.svg">
    <img src="assets/logo/svg/adyton-logo.svg" alt="Adyton" width="320">
  </picture>
</h1>

Adyton is a LoRA: a small set of trained weights that adapts an open language model to write in the voice of the world's liturgies. It writes prayers, hymns, litanies, rites and blessings, in English and in Japanese.

It is the shared model behind the speculative religion works in the series _Machines for Believing: Computational Faith in the Age of AI_ (_信じるための機械 〜AI時代における演算型信仰〜_), a series of speculative designs based on the history of religious practice. Every work in the series draws on the same model, so they all speak with one liturgical voice.

This repository holds the training corpus and the tools that build it, choose the god's replies and train the LoRA. The details, and the story of how it was made round by round, are in the [wiki](https://github.com/LatentMediaLab/adyton/wiki).

## Status

- **Corpus:** done. 1,685,400 English words from 52 sources, and 2,431,764 Japanese characters from 36.
- **Base model:** llm-jp-4 8B, its instruct checkpoint.
- **Training:** the current adapter, `full-staged`, was trained on 26 December 2026. Rated blind, it is the best yet.
- **In progress:** the [fifth round](https://github.com/LatentMediaLab/adyton/wiki/Fifth-round), which trains the god's second turn in a conversation.
- **Weights:** not released yet.

## How it works

1. **[The corpus](https://github.com/LatentMediaLab/adyton/wiki/The-corpus):** the words said, sung or chanted in worship, from the world religions, the state cults of ancient civilisations, oracles and prophecy, folk and esoteric religion, and Indigenous ceremonies. It includes the words of gods given through prophets and mediums, the voice the model speaks in.
2. **[The training mix](https://github.com/LatentMediaLab/adyton/wiki/The-training-mix):** the corpus balanced so that no tradition or language dominates by sheer volume.
3. **[The god's replies](https://github.com/LatentMediaLab/adyton/wiki/How-the-replies-are-chosen):** seekers' questions, answered by the god itself. An earlier adapter writes several replies to every question, filters and two judging models choose among them, and the artist reviews the choice. No person and no outside model writes them, and none [names a religion](https://github.com/LatentMediaLab/adyton/wiki/Names-and-voice).
4. **[Training](https://github.com/LatentMediaLab/adyton/wiki/Training):** a LoRA on [llm-jp-4 8B instruct](https://github.com/LatentMediaLab/adyton/wiki/Choosing-the-base-model), on a GPU through Hugging Face Jobs.
5. **[Running it](https://github.com/LatentMediaLab/adyton/wiki/Running-it):** on the works' own Mac, on a 4-bit copy of the model, with the adapter switched on for the god and off for everything else.

## Licensing

- **The texts** are all public domain, CC0 or CC-BY ([Licensing](https://github.com/LatentMediaLab/adyton/wiki/Licensing)). [`SOURCES.md`](SOURCES.md) lists every one. If you redistribute the corpus or the model, credit the one CC-BY text: _"Siddur Ashkenaz, translation based on the Metsudah linear siddur by Avrohom Davis (1981), via Sefaria, CC-BY."_
- **Indigenous ceremonies** are included only if recorded by or with their community and not secret. If a community asks for its texts to be taken out, they will be removed from the corpus and from every model trained after that ([The corpus](https://github.com/LatentMediaLab/adyton/wiki/The-corpus#indigenous-ceremonies)).
- **The code** is under the European Union Public Licence 1.2 ([`LICENSE.md`](LICENSE.md)).
- **The weights,** once released, will be a LoRA on llm-jp-4 8B, which is under Apache 2.0.

## Rebuilding the corpus

The corpus tools need only the Python 3.11+ standard library:

```
python3 -I tools/fetch.py     # downloads anything missing, politely (pauses between requests)
python3 -I tools/build.py     # cleans everything and regenerates corpus/ and SOURCES.md
python3 -I tools/dialogues.py # mines the question-and-answer pairs into corpus/dialogues.jsonl
```

The training tools need `mlx-lm`, `tokenizers` and `huggingface_hub`. See [Layout and rebuilding](https://github.com/LatentMediaLab/adyton/wiki/Layout-and-rebuilding) for every file and command.

## Layout

```
corpus/       the manifest of sources, the cleaned texts and their chunks, the dialogue pairs, the names list
tools/        fetching and cleaning, the training mix, the god's replies, training and rating
pilot/        the seekers' questions and the artist's marks; every round's outputs go to pilot/out/ (not in git)
SOURCES.md    every text, with its translator, date, licence and size (written by tools/build.py)
assets/logo/  the logo
```
