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

## Credits, licensing and AI disclosure

### Credits

- **[(A) Rizan](https://github.com/matsurinoyama)**, the artist, conceived and directed Adyton, decided what it is trained on and by what rules, rated its blind sheets, reviewed the replies chosen for training, and made the logo.
- **The texts** are the work of the translators, editors and scribes listed in [`SOURCES.md`](SOURCES.md), and of the communities who chose to have their ceremonies written down: the Mohawk and Onondaga chiefs who kept the books of the Condolence Council, the Seneca preachers of the Gaiwiio, the Osage priests of the child-naming rite, and Chiri Yukie, who wrote down her people's kamuy yukar. These texts were scraped through Wikisource, Project Gutenberg, Sefaria, SuttaCentral, Aozora Bunko, the National Diet Library Digital Collections, the Internet Archive and avesta.org.
- **The base model** is [llm-jp-4 8B](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct), by LLM-jp at the National Institute of Informatics.
- **Training and running** use Apple's MLX and mlx-lm, and Hugging Face's transformers, PEFT and Jobs.

### Licensing

- **The texts** are all public domain, CC0 or CC-BY ([Licensing](https://github.com/LatentMediaLab/adyton/wiki/Licensing)). [`SOURCES.md`](SOURCES.md) lists every one. If you redistribute the corpus or the model, credit the one CC-BY text: _"Siddur Ashkenaz, translation based on the Metsudah linear siddur by Avrohom Davis (1981), via Sefaria, CC-BY."_ Indigenous ceremonies are included only if recorded by or with their community and not secret. If a community asks for its texts to be taken out, they will be removed from the corpus and from every model trained after that ([The corpus](https://github.com/LatentMediaLab/adyton/wiki/The-corpus#indigenous-ceremonies)).
- **The code, weights, and documentation** are under the Apache License 2.0 ([`LICENSE`](LICENSE)). The texts and the logo are not: [`NOTICE`](NOTICE) says what it does not cover.
- **The logo** (`assets/logo/`) is copyright 2026 (A) Rizan, all rights reserved.

### AI disclosure

Adyton is an AI model: the god's words in the works are generated by it, not written by a person. Other AI systems took part in making it:

- **The god's replies** that Adyton is trained on were written by earlier versions of Adyton itself. Code filters them, the llm-jp-4 instruct model scores them, Gemma 4 31B (Google) rates them, and the artist reviews the choice. No person and no other model wrote them. Only the second pilot round trained on replies drafted by another model, qwen3:14b (Alibaba's Qwen), and nothing of that round is in the current adapter ([Second round](https://github.com/LatentMediaLab/adyton/wiki/Second-round)).
- **The seekers' questions** are only context: the model does not learn to write them. 793 were written by Gemini (Google) and Qwen (Alibaba), from prompts written with Claude (Anthropic). The pilot's first 156 training questions, and 24 of the 30 eval questions, were written by Claude; the other 6 come from shinkyou. From the fifth round, Gemma 4 writes the seekers' second words.
- **Ratings:** besides the artist's, replies are rated by Gemma 4 31B, through Google's Gemini API, and by llm-jp-4.2-8b-thinking (LLM-jp).
- **Machine reading:** many of the texts are OCR, by the National Diet Library and the Internet Archive, and the noisiest OCR pieces were found by scoring them with llm-jp-4. The English translations shown beside the Japanese on the artist's rating sheets were made by language models, for reading only.
- **Code and documentation:** the tools, the corpus manifest and its cleaning rules, the names list, the hand-picked dialogue pairs, the prompts given to the other models, the god's two one-line identities, this README and the wiki were written by Claude (Anthropic), through Claude Code, at the artist's direction.
