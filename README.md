<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/svg/adyton-logo-dark.svg">
    <img src="assets/logo/svg/adyton-logo.svg" alt="Adyton" width="320">
  </picture>
</h1>

<p align="center">
  <a href="https://huggingface.co/matsurinoyama/adyton"><b>Model</b></a> ·
  <a href="https://huggingface.co/spaces/matsurinoyama/adyton-altar"><b>Demo</b></a> ·
  <a href="https://github.com/LatentMediaLab/adyton/wiki"><b>Wiki</b></a>
</p>

Adyton is a language model trained on the world's liturgies. It speaks as a god: a seeker says something, and it answers with an oracle, in English or in Japanese. It is an open model, llm-jp-4 8B, adapted with a LoRA, a small set of trained weights.

It is the shared model behind the speculative religion works in the series _Machines for Believing: Computational Faith in the Age of AI_ (_信じるための機械 〜AI時代における演算型信仰〜_), a series of speculative designs based on the history of religious practice. Every work in the series draws on the same model, so they all speak with one liturgical voice.

This repository holds the training corpus, the tools that build it, choose the god's replies and train the LoRA, and the code of the demo. The details, and the story of how it was made round by round, are in the [wiki](https://github.com/LatentMediaLab/adyton/wiki).

## Status

- **Corpus:** done. 3,398,119 English words from 78 sources, and 3,811,632 Japanese characters from 46.
- **Base model:** llm-jp-4 8B, its instruct checkpoint.
- **Version:** 1.1, the thirteenth round of training, of 1 January 2027. Version 1.0 was the eleventh. How it was tested, and its known weaknesses, are on the [model card](https://huggingface.co/matsurinoyama/adyton#evaluation).
- **Weights:** [matsurinoyama/adyton](https://huggingface.co/matsurinoyama/adyton) on Hugging Face, in full precision, with the LoRA merged in.
- **Demo:** [The Altar Before the Adyton](https://huggingface.co/spaces/matsurinoyama/adyton-altar), a chat in the browser.

## How it works

1. **[The corpus](https://github.com/LatentMediaLab/adyton/wiki/The-corpus):** the words said, sung or chanted in worship, from the world religions, the state cults of ancient civilisations, oracles and prophecy, folk and esoteric religion, and Indigenous ceremonies. It includes the words of gods given through prophets and mediums, the voice the model speaks in, and, from the next version, every book that a tradition holds to be of divine origin, in full where an old enough translation exists: the Bible in both languages; and in English the four Vedas, the principal Upanishads, the Avesta's Yasna, Gathas and Vendidad, the Corpus Hermeticum, and the many hymns of the Sikh scriptures that Macauliffe translated.
2. **[The training mix](https://github.com/LatentMediaLab/adyton/wiki/The-training-mix):** the corpus balanced so that no tradition or language dominates by sheer volume. From the next version, the texts of religious movements founded since 1800 are read passage by passage, and passages that set one people above the others or make the state and its wars sacred are left out.
3. **[The god's replies](https://github.com/LatentMediaLab/adyton/wiki/How-the-replies-are-chosen):** seekers' questions, answered by the god itself. An earlier adapter writes several replies to every question, filters and judging models narrow them down, and the artist chooses. No person and no outside model writes them, and none [names a religion](https://github.com/LatentMediaLab/adyton/wiki/Names-and-voice).
4. **[Training](https://github.com/LatentMediaLab/adyton/wiki/Training):** a LoRA on [llm-jp-4 8B instruct](https://github.com/LatentMediaLab/adyton/wiki/Choosing-the-base-model), on a GPU through Hugging Face Jobs. It learns the liturgy first, then the god's replies, and then which replies are better, from the artist's marks and choices.
5. **[Running it](https://github.com/LatentMediaLab/adyton/wiki/Running-it):** on the works' own Mac, on a 4-bit copy of the model, with the adapter switched on for the god and off for everything else.

## Rebuilding the corpus

The corpus tools need only the Python 3.11+ standard library:

```
python3 -I tools/fetch.py     # downloads anything missing, politely (pauses between requests)
python3 -I tools/build.py     # cleans everything and regenerates corpus/ and SOURCES.md
python3 -I tools/dialogues.py # mines the question-and-answer pairs into corpus/dialogues.jsonl
```

The training tools need `mlx-lm`, `tokenizers` and `huggingface_hub`, and rating the replies needs a Gemini API key. See [Layout and rebuilding](https://github.com/LatentMediaLab/adyton/wiki/Layout-and-rebuilding) for every file and command.

## Layout

```
corpus/       the manifest of sources, the cleaned texts and their chunks, the dialogue pairs, the names list,
              and the passages of modern movements left out of training
tools/        fetching and cleaning, the training mix, the god's replies, training and rating
pilot/        the seekers' questions and the artist's marks; every round's outputs go to pilot/out/ (not in git)
SOURCES.md    every text, with its translator, date, licence and size (written by tools/build.py)
space/        the demo, adyton-altar
assets/logo/  the logo
```

## Credits, licensing and AI disclosure

### Credits

- **[(A) Rizan](https://github.com/matsurinoyama)**, the artist, conceived and directed Adyton, decided what it is trained on and by what rules, rated its blind sheets, marked and chose the replies it learnt from, and made the logo.
- **The texts** are the work of the translators, editors and scribes listed in [`SOURCES.md`](SOURCES.md), and of the communities who chose to have their ceremonies written down: the Mohawk and Onondaga chiefs who kept the books of the Condolence Council, the Seneca preachers of the Gaiwiio, the Osage priests of the child-naming rite, and Chiri Yukie, who wrote down her people's kamuy yukar. These texts were scraped through Wikisource, Project Gutenberg, Sefaria, SuttaCentral, Aozora Bunko, the National Diet Library Digital Collections, the Internet Archive and avesta.org.
- **The base model** is [llm-jp-4 8B](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct), by LLM-jp at the National Institute of Informatics.
- **Training and running** use Apple's MLX and mlx-lm, and Hugging Face's transformers, PEFT and Jobs.

### Licensing

- **The texts** are all public domain, CC0 or CC-BY ([Licensing](https://github.com/LatentMediaLab/adyton/wiki/Licensing)). [`SOURCES.md`](SOURCES.md) lists every one. If you redistribute the corpus or the model, credit the one CC-BY text: _"Siddur Ashkenaz, translation based on the Metsudah linear siddur by Avrohom Davis (1981), via Sefaria, CC-BY."_ Indigenous ceremonies are included only if recorded by or with their community and not secret. If a community asks for its texts to be taken out, they will be removed from the corpus and from every model trained after that ([The corpus](https://github.com/LatentMediaLab/adyton/wiki/The-corpus#indigenous-ceremonies)).
- **The code, weights, and documentation** are under the Apache License 2.0 ([`LICENSE`](LICENSE)). The texts and the logo are not: [`NOTICE`](NOTICE) says what it does not cover.
- **The logo** (`assets/logo/`) is copyright 2026 (A) Rizan, all rights reserved.

### AI disclosure

Adyton is an AI model: the god's words in the works are generated by it, not written by a person. Other AI systems took part in making it:

- **The god's replies** that Adyton is trained on were written by earlier versions of Adyton itself. Code filtered them, the llm-jp-4 instruct model and Gemma 4 31B (Google) scored and rated them, and the artist chose among them and marked them. Some of the labels in the later rounds are from Google's Decisions API (`gemini-decision-2`), not the artist: 73 of round 7's drops, 367 of round 11's 529 choices between two replies, and all 1,382 of round 13's. No person and no other model wrote them. Only the second pilot round trained on replies drafted by another model, qwen3:14b (Alibaba's Qwen), and nothing of that round is in the current model ([Second round](https://github.com/LatentMediaLab/adyton/wiki/Second-round)).
- **The seekers' questions** are only context: the model does not learn to write them. 793 were written by Gemini (Google) and Qwen (Alibaba), from prompts written with Claude (Anthropic). The pilot's first 156 training questions, and 24 of the 30 eval questions, were written by Claude; the other 6 come from shinkyou. From the fifth round, Gemma 4 wrote the seekers' second words. For round 13, Gemini wrote new questions on the corpus's teachings, picked the key lines of each passage, and wrote messages from people in distress. It also wrote the questions and messages the model was tested on.
- **Ratings:** besides the artist's, replies were rated by Gemma 4 31B, through Google's Gemini API, and by llm-jp-4.2-8b-thinking (LLM-jp). From the sixth round, they are rated by Google's Decisions API.
- **The demo:** Qwen3-8B (Alibaba) reads what visitors say and what the god answers. Where a visitor seems to mean harm, the god gives only words of Adyton's that were spoken beforehand, filtered by Gemini, and approved by the artist. Conversations are saved without a name or account, to train later versions, unless the visitor unticks the box to keep them.
- **Machine reading:** many of the texts are OCR, by the National Diet Library and the Internet Archive, and the noisiest OCR pieces were found by scoring them with llm-jp-4. Which passages of the modern movements' texts are left out of the training was decided by Gemini (Google): Gemini Flash read all of them, and Gemini Pro read the Ōmoto Shin'yu again. The artist chose which texts are read this way; the criteria they are read against are in a prompt written by Claude. The English beside each passage left out was written by Gemini, for reading only. The English translations shown beside the Japanese on the artist's rating sheets were made by language models, for reading only.
- **Code and documentation:** the tools, the corpus manifest and its cleaning rules, the names list, the hand-picked dialogue pairs, the prompts given to the other models, the god's two one-line identities, the demo, this README and the wiki were written by Claude (Anthropic), through Claude Code, at the artist's direction.
