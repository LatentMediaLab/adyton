# Adyton

Adyton is a LoRA: a small set of trained weights that adapts an open language model to write in the voice of the world's liturgies. It writes prayers, hymns, litanies, rites and blessings, in English and in Japanese.

It is the shared model behind the speculative religion works in the series *信じるための機械 〜AI時代における演算型信仰〜：宗教実践の歴史に基づくスペキュラティヴ・デザインの連作* (*Machines for Believing: Computational Faith in the Age of AI*, a series of speculative designs based on the history of religious practice). Every work in the series draws on the same model, so they all speak with one liturgical voice.

This repository holds what the model is made from and how it is made: the training corpus, the tools that build it, and the tests used to choose a base model. The trained weights are not here yet.

## Status

- **Corpus:** done. 1,390,882 English words from 34 sources, and 1,400,098 Japanese characters from 29 sources.
- **Base model:** being chosen, December 2026. See [Choosing the base model](#choosing-the-base-model).
- **Training:** not started. The plan is to train with [mlx-lm](https://github.com/ml-explore/mlx-lm) on an Apple M2 Max with 32 GB of memory.

## Choosing the base model

A LoRA is trained on top of one base model and only works with that model, so this choice decides what Adyton can do and what it runs on. The base model must:

- **Be a pretrained base checkpoint, not a chat model.** The adapter should learn the liturgies' voice, not fight an assistant's habits.
- **Write Japanese well,** because the works are made for a Japanese audience.
- **Have a licence that allows the trained weights to be shared.** All three candidates are Apache 2.0.
- **Be small enough to train on a 32 GB Apple-silicon Mac.**

The candidates are llm-jp-4-8b-base (LLM-jp, National Institute of Informatics), Qwen3.5-9B-Base (Alibaba's Qwen team) and Gemma 4 12B (Google). [`tools/compare_bases.py`](tools/compare_bases.py) compares them on this corpus in two ways:

- **Tokens:** how many tokens each tokenizer needs for the text. Fewer tokens mean faster training and more text in each training window.
- **Bits per character:** how well each base model already predicts passages from the corpus. Lower is better.

Tokens needed for the whole corpus:

| Tokenizer | Vocabulary | Japanese: tokens per character | English: tokens per word |
|---|---:|---:|---:|
| Qwen3 (for reference) | 151,665 | 0.896 | 1.374 |
| Qwen3.5 | 248,066 | 0.829 | 1.396 |
| Gemma 4 | 262,144 | 0.837 | 1.361 |
| llm-jp-4 | 196,608 | 0.759 | 1.345 |

llm-jp-4 needs about 15% fewer tokens than Qwen3 for the Japanese text. In English, the four are within 4% of each other. The bits-per-character scores are still being run and will be added here.

## The corpus

The corpus holds the words said, sung or chanted in worship, in English and in Japanese: prayers, hymns, litanies, rites, blessings, and the scripture each tradition recites aloud.

The two languages are kept apart, in separate files, so they can be weighted or used on their own. The Japanese layer is there because the model is meant for a Japanese audience. It holds:

- the texts Japanese worshippers actually say: norito, the sutras as chanted in kanbun, the Japanese Orthodox, Catholic and Anglican service books, and Tenrikyo's Mikagura-uta;
- the sacred songs of the Ainu and of the Ryukyu Kingdom;
- for traditions with no Japanese liturgy of their own, the early-20th-century Japanese translations of their scriptures.

## What counts as liturgical here

- **In:** prayer books, service books, hymnals, chant collections, ritual formulas, and recited scripture where recitation *is* the worship (the Psalms, the Qur'an, paritta chants, Vedic hymns, the Japji).
- **Out:** commentary, theology, history, sermons, and the scholarly apparatus around old translations: prefaces, footnotes, page numbers, indexes.

## Licensing

Every text is public domain, CC0 or CC-BY, so the corpus and any weights trained on it can be shared.

- **Public domain (English):** all were published before 1931, so they are public domain in the US. Most of the translators died long enough ago that the texts are out of copyright under life+70 rules too. I have not checked every death date, so check local law before you redistribute outside the US.
- **Public domain (Japanese):** every Japanese text is public domain in both Japan and the US. Either it was published before 1931, or its Japanese copyright had already ended by 1 January 1996: the author died in 1945 or earlier, or it is a corporate work published in 1945 or earlier, such as a church's service book. That date matters because the US restored copyright in 1996 to Japanese works still protected in Japan then, so a 1935 Catholic prayer book only counts as free if its Japanese term had run out by that day. The National Diet Library marks every scan used here as public domain (PDM).
- **Not used: Wikisource contributors' own work.** Japanese Wikisource pages often add readings (読み), kundoku (訓読), modern translations (現代語訳) or newer hymnal versions beside the old text. Those additions are either contributors' own writing under CC BY-SA or still in copyright, so the build drops those sections and keeps only the original.
- **CC0:** the SuttaCentral and Sefaria community translations.
- **CC-BY:** the Metsudah Siddur translation on Sefaria. If you redistribute the corpus or the model, credit it: *"Siddur Ashkenaz, translation based on the Metsudah linear siddur by Avrohom Davis (1981), via Sefaria, CC-BY."*

### Left out on purpose

- **Orthodox Daily Prayers** (St. Tikhon's, 1982). Gutenberg treats it as public domain in the US, but it is still in copyright elsewhere.
- **Bahá'í prayers.** The Gutenberg edition is marked as copyrighted.
- **Modern rewordings found inside old texts.** Wikisource contributors have reworded Rig Veda Book 10, Hymn 34, and avesta.org's Afrinagan Dahman is a later translation, not the Sacred Books of the East one. Neither is clearly public domain, so both are cut. The notes column in the table records each cut like this.
- **Indigenous ceremonies** (Navajo chants, the Iroquois Condolence ritual and others). Public-domain ethnographic records of them exist, but these are the living sacred practices of particular communities. Whether to include them is a decision for the project, not the scraper. Japan's own indigenous traditions are the exception: the project chose to include Chiri Yukie's *Ainu Shin'yōshū* (アイヌ神謡集, 1923) and the Ryukyuan *Omoro Sōshi* (おもろさうし). Both were already published, public-domain books.
- **Japanese texts that are still in copyright, or may be:** the Jinja Honchō Ōharae (1948; public domain in Japan, but it may still be in copyright in the US, and its text is nearly the same as the 1914 Home Ministry Ōharae, which is included), the modern Catholic Hail Mary (2011), the 2000 common Lord's Prayer, and postwar hymnals. The Japanese Qur'an on Wikisource is an editor's private translation under CC BY-SA, so the 1920 Sakamoto translation is used instead. The *Omoro Sōshi* on Japanese Wikisource appears to take its kanji from a modern edition that is still in copyright, and has been nominated for deletion there, so Iha Fuyū's 1925 edition is used instead.

## Known gaps

- **Vedas:** the Samaveda is not fully transcribed on Wikisource and is not included. Only Book 1 of the Atharva-Veda and Kanda I of the Yajurveda are included.
- **Shinto (English):** eight norito from the Engishiki: Satow's Toshigoi, Kasuga, Hirose, Tatsuta, Hirano, Ōtono-hogai and Mikado prayers (1879–1881) and Florenz's Ōharae (1899). No later norito has a public-domain English translation. Everything but the Toshigoi is OCR of archive.org scans of the *Transactions of the Asiatic Society of Japan*, so expect some misread words. The Japanese layer has every norito of the Engishiki in the original, plus later Shinto prayers.
- **Jainism:** the Kalpa Sutra is cleaned OCR, so expect some garbled names.
- **Zoroastrianism:** the Yasna is represented only by an anthology selection. avesta.org asks crawlers to stay off its Yasna pages, so it is not scraped.
- **Japanese: no Judaism, Sikhism, Confucianism or ancient Greek religion.** No public-domain Japanese siddur, Guru Granth Sahib, Confucian ritual text or Orphic hymns could be found in a usable form. Hebrew liturgy reaches the Japanese layer only through the Psalms.
- **Japanese OCR:** the Qur'an, Avesta, Rig Veda, Bhagavad Gita, Kalpa Sutra and Book of the Dead come from the National Diet Library's OCR of the *Sekai Seiten Zenshū* (世界聖典全集, 1920–1929). The build drops furigana, running heads and page numbers, but expect misread kanji, stray verse numbers, the odd repeated phrase and some lines of nonsense. In the Book of the Dead, text the OCR read off the plates and most of Budge's descriptions of the vignettes are removed. The Engishiki norito (from the 1929 *Kōtei Engishiki*), Hirata Atsutane's *Maichō shinpai-shi*, the Izumo Taishakyō *Nenchū haijiryaku* (1885) and the Tenrikyo norito collection (1901) are NDL OCR too. In them the build removes the editors' notes on manuscript variants, running heads and reading glosses where it can recognise them, but some remain. Most of the Japanese texts, OCR or not, are in prewar spelling (歴史的仮名遣い) and old kanji.
- **Ainu:** the *Ainu Shin'yōshū* is in the Japanese layer as Chiri Yukie's own Japanese translation of its thirteen kamuy yukar. The Ainu original, which she wrote down in Latin script, is left out, as are her preface and notes.
- **Ryukyuan:** the *Omoro Sōshi* (all 22 books, about 1,550 songs) is the National Diet Library's OCR of Iha Fuyū's *Kōtei Omoro Sōshi* (校訂おもろさうし, 1925). It is the noisiest text in the corpus. The build repairs the commonest misreadings (the repeat mark 又 read as katakana, the old kana し read as kanji) and sets one song to a paragraph, but expect wrong kana, book titles run into the line before them, and some of the old glosses that were printed beside the songs left inside the lines.
- **Japanese Buddhism:** the sutras are in kanbun (classical Chinese), as Japanese temples chant them. Chapter 16 of the Lotus Sutra is not transcribed on Wikisource, so only chapters 2 and 25 are included.
- **Japanese Orthodox psalter:** the twentieth kathisma (Psalms 143–150) is not transcribed on Wikisource. The Meiji Protestant psalter is complete.
- **Balance:** in English, Christianity (33%) and Hinduism (24%, mostly the Rig Veda) supply over half the words, and Shinto, Confucianism and Sikhism are each under 1%. In Japanese, three long OCR texts, the Qur'an (20%), the Avesta (20%) and the Book of the Dead (17%), make up nearly three fifths of the characters, and the eleven OCR texts together make up three quarters. Of Japan's own traditions, only the Ryukyuan *Omoro Sōshi* (10%) is large: Buddhism is 5%, the Ainu songs 1.4%, Shinto 1.4% and Tenrikyo 0.9%. Weight or sample by tradition at training time if every voice should carry equally, and consider down-weighting the OCR texts so their noise does not set the model's style. The tables below give the counts.

## Layout

```
corpus/sources.toml     the manifest: every source, its licence, and how it is fetched and cleaned
corpus/raw/             downloads (not in git; rebuilt by tools/fetch.py)
corpus/clean/<language>/<tradition>/<id>.txt   one cleaned text per source (language: en, ja)
corpus/corpus.en.jsonl  the English text in ~1,500-token chunks (6,000 characters), with metadata
corpus/corpus.ja.jsonl  the Japanese text in 2,000-character chunks, with metadata
tools/fetch.py          downloads the sources
tools/build.py          cleans them, writes the JSONL, and rewrites the table below
tools/compare_bases.py  compares candidate base models on the corpus (see Choosing the base model)
```

Each line of the JSONL files has the fields `id`, `source`, `language`, `tradition`, `branch`, `title`, `license` and `text`. In English, prose that was hard-wrapped in the source is rejoined into one line per paragraph, and verse keeps its lines. Japanese text keeps all its line breaks.

## Rebuilding

The corpus tools need only the Python 3.11+ standard library. `tools/compare_bases.py` also needs `tokenizers` for the token count and `mlx-lm` for the scores.

```
python3 -I tools/fetch.py     # downloads anything missing, politely (pauses between requests)
python3 -I tools/build.py     # cleans everything and regenerates corpus/ and the table below
```

The fetcher keeps to each site's rules. Wikisource is read through its API, with pauses between requests (8 seconds on Japanese Wikisource, which rate-limits harder), and avesta.org's robots.txt exclusions are respected. Aozora Bunko texts are downloaded as its published zip files, and the National Diet Library's OCR through its public API, outside the paths its robots.txt excludes. sacred-texts.com sits behind a bot wall, so it is not used. Its texts were taken from Wikisource, Gutenberg or avesta.org instead.

To add a text, add a `[[source]]` entry to `corpus/sources.toml`, run both commands, and read the result in `corpus/clean/`.

## Sources

Retrieved December 2026. Counts are after cleaning: words for English, characters (not counting spaces or line breaks) for Japanese.

<!-- sources:start -->
### English

| Tradition | Text | Translator / editor | Date | Licence | Words | Source |
|---|---|---|---|---|---:|---|
| Christianity (Anglican) | **The Book of Common Prayer, with the Scottish Liturgy**<br>*From Morning Prayer to the end of the occasional offices and Psalter; the calendar, lectionary tables and Thirty-Nine Articles are left out.* | Church of England / Episcopal Church in Scotland | 1662; Scottish edition 1912 | Public domain (US) | 179,890 | <https://www.gutenberg.org/ebooks/29622> |
| Christianity (Early Church) | **Early Liturgies: St James, St Mark, the Holy Apostles (Addai and Mari)** | Ante-Nicene Fathers vol. VII, ed. Roberts, Donaldson & Coxe | 1886 | Public domain | 20,558 | <https://en.wikisource.org/wiki/Ante-Nicene_Fathers/Volume_VII/Early_Liturgies> |
| Christianity (Eastern Orthodox) | **Book of Needs of the Holy Orthodox Church** | G. V. Shann (tr.) | 1894 | Public domain | 56,716 | <https://www.gutenberg.org/ebooks/71513> |
| Christianity (Eastern Orthodox) | **Hymns of the Greek Church** | John Brownlie (tr.) | 1900 | Public domain | 6,289 | <https://www.gutenberg.org/ebooks/27848> |
| Christianity (Roman Catholic) | **The Complete Manual of Catholic Piety** | William Gahan (comp.) | 19th c. | Public domain | 138,304 | <https://www.gutenberg.org/ebooks/62988> |
| Christianity (Protestant) | **Hymns and Spiritual Songs** | Isaac Watts | 1707 | Public domain | 54,178 | <https://www.gutenberg.org/ebooks/13341> |
| Judaism (Ashkenazi) | **Siddur Ashkenaz (weekday and Shabbat services)** | Avrohom Davis, after the Metsudah linear siddur, via Sefaria | 1981 | CC-BY | 61,105 | <https://www.sefaria.org/Siddur_Ashkenaz> |
| Judaism (Ashkenazi) | **Siddur Ashkenaz (festivals, Selichot, Shabbat morning)**<br>*Only the services the Metsudah translation above does not cover.* | Sefaria Community Translation | 21st c. | CC0 | 12,918 | <https://www.sefaria.org/Siddur_Ashkenaz> |
| Judaism (Sephardi / Mizrahi) | **Siddur Edot HaMizrach** | Sefaria Community Translation | 21st c. | CC0 | 35,852 | <https://www.sefaria.org/Siddur_Edot_HaMizrach> |
| Judaism | **Pesach Haggadah** | Sefaria Edition | 21st c. | CC0 | 11,632 | <https://www.sefaria.org/Pesach_Haggadah> |
| Judaism | **Psalms (Tehillim)** | Jewish Publication Society | 1917 | Public domain | 44,084 | <https://www.sefaria.org/Psalms> |
| Islam | **The Meaning of the Glorious Koran**<br>*Pickthall's lines only, taken from Gutenberg's three-translation edition.* | Marmaduke Pickthall (tr.) | 1930 | Public domain (US) | 155,357 | <https://www.gutenberg.org/ebooks/16955> |
| Hinduism (Vedic) | **The Hymns of the Rigveda**<br>*Book 10, Hymn 34 is left out: Wikisource editors have reworded it, so it is no longer Griffith's public-domain text. The editorial notes after Book 4, Hymn 27 are removed.* | Ralph T. H. Griffith (tr.) | 1896 | Public domain | 300,266 | <https://en.wikisource.org/wiki/The_Hymns_of_the_Rigveda> |
| Hinduism (Vedic) | **Hymns of the Atharva-Veda**<br>*Only Book 1 is transcribed on Wikisource; Whitney's complete translation there is mostly philological notes, so it is not used.* | Ralph T. H. Griffith (tr.) | 1895 | Public domain | 2,211 | <https://en.wikisource.org/wiki/Hymns_of_the_Atharva-Veda> |
| Hinduism (Vedic) | **The Veda of the Black Yajus School (Taittiriya Samhita), Kanda I**<br>*Only Kanda I is transcribed on Wikisource.* | Arthur Berriedale Keith (tr.) | 1914 | Public domain | 5,860 | <https://en.wikisource.org/wiki/The_Veda_of_the_Black_Yajus_School> |
| Hinduism | **The Song Celestial (Bhagavad-Gita)** | Edwin Arnold (tr.) | 1885 | Public domain | 18,976 | <https://www.gutenberg.org/ebooks/2388> |
| Hinduism (Vedanta) | **The Upanishads**<br>*Verses and peace chants only; the translator's commentary is left out.* | Swami Paramananda (tr.) | 1919 | Public domain | 5,666 | <https://www.gutenberg.org/ebooks/3283> |
| Buddhism (Theravada) | **Paritta and daily chanting: Khuddakapatha and protective discourses** | Bhikkhu Sujato (tr.), SuttaCentral | 2018–2021 | CC0 | 7,195 | <https://suttacentral.net/kp> |
| Buddhism (Theravada) | **Dhammapada** | Bhikkhu Sujato (tr.), SuttaCentral | 2021 | CC0 | 9,979 | <https://suttacentral.net/dhp> |
| Buddhism (Mahayana) | **The Diamond Sutra**<br>*The translator's introduction and notes are left out.* | William Gemmell (tr.) | 1912 | Public domain | 11,418 | <https://www.gutenberg.org/ebooks/64623> |
| Buddhism (Mahayana) | **The Lotus of the Wonderful Law**<br>*Soothill's abridged translation.* | W. E. Soothill (tr.) | 1930 | Public domain (US) | 41,342 | <https://www.gutenberg.org/ebooks/79267> |
| Buddhism (Jodo Shinshu) | **Buddhist Psalms (Shinran's wasan)** | S. Yamabe & L. Adams Beck (tr.) | 1921 | Public domain | 13,190 | <https://www.gutenberg.org/ebooks/7015> |
| Sikhism | **Japji, Rahiras and Sohila (daily prayers)** | Max Arthur Macauliffe (tr.) | 1909 | Public domain | 6,962 | <https://en.wikisource.org/wiki/The_Sikh_Religion/Volume_1> |
| Zoroastrianism | **Prayers from the Yasna (selections)**<br>*Short: the anthology prints only these prayers from the Yasna and Vendidad.* | L. H. Mills (tr.), in Sacred Books of the East, ed. Epiphanius Wilson | 1887; anthology 1900 | Public domain | 3,178 | <https://www.gutenberg.org/ebooks/12894> |
| Zoroastrianism | **Visperad** | L. H. Mills (tr.), SBE vol. 31, via avesta.org | 1887 | Public domain | 6,266 | <https://www.avesta.org/visperad/vrsbe.htm> |
| Zoroastrianism | **Khorda Avesta: Afrinagans, Sirozas and Yashts**<br>*Only avesta.org's pages of the SBE translations. The Afrinagan Dahman is left out: SBE omits it, and the version on avesta.org is a later translation of unclear licence. avesta.org's 1995 edition notices and editor's notes are stripped.* | James Darmesteter (tr.), SBE vol. 23; Afrinagans by L. H. Mills (tr.), SBE vol. 31; via avesta.org | 1883–1887 | Public domain | 54,163 | <https://www.avesta.org/ka/index.html> |
| Jainism (Svetambara) | **Kalpa Sutra**<br>*OCR text of the 1884 printing, cleaned; expect occasional OCR errors.* | Hermann Jacobi (tr.), SBE vol. 22 | 1884 | Public domain | 21,432 | <https://archive.org/details/gainasutras01jacouoft> |
| Shinto | **Toshigoi no Matsuri norito (the Praying for Harvest), from Ancient Japanese Rituals, Part 1**<br>*The norito itself (the Toshigoi harvest prayer, from the Engishiki); Satow's long commentary is left out.* | Ernest Satow (tr.) | 1879 | Public domain | 1,287 | <https://en.wikisource.org/wiki/Transactions_of_the_Asiatic_Society_of_Japan/Series_1/Volume_7/Ancient_Japanese_Rituals,_Part_1> |
| Shinto | **Norito of the Kasuga, Hirose, Tatsuta, Hirano, Ōtono-hogai and Mikado services, from Ancient Japanese Rituals, Parts 2 and 3**<br>*OCR of the Transactions of the Asiatic Society of Japan, vol. 7 (https://archive.org/details/in.ernet.dli.2015.70893) and vol. 9 (https://archive.org/details/in.ernet.dli.2015.70895). Only Satow's translations are kept; his introductions and notes are left out, as is the Toshigoi norito of Part 1 (see norito-satow). He gave no full translation of norito 6 and 7, which repeat earlier ones. Expect occasional OCR errors.* | Ernest Satow (tr.) | 1879–1881 | Public domain | 2,846 | <https://archive.org/details/in.ernet.dli.2015.70893> |
| Shinto | **Minadzuki Tsugomori no Oho-harahe (the Great Purification of the last day of the sixth month), from Ancient Japanese Rituals, Part 4**<br>*OCR of the Transactions of the Asiatic Society of Japan, vol. 27. Only the translation is kept; Florenz's introduction and notes are left out. Expect occasional OCR errors.* | Karl Florenz (tr.) | 1899 | Public domain | 1,143 | <https://archive.org/details/in.ernet.dli.2015.70915> |
| Taoism | **The Tao Teh King** | James Legge (tr.) | 1891 | Public domain | 10,657 | <https://www.gutenberg.org/ebooks/216> |
| Confucianism (Zhou ritual) | **The Shih King: Odes of the Temple and the Altar (sacrificial odes of Shang and Zhou, praise odes of Lu)**<br>*The temple liturgy only, without Legge's notes.* | James Legge (tr.), Sacred Books of the East vol. 3 | 1879 | Public domain | 5,104 | <https://en.wikisource.org/wiki/Sacred_Books_of_the_East/Volume_3/The_Shih/Odes_of_the_Temple_and_the_Altar> |
| Ancient Egyptian religion | **The Book of the Dead (Papyrus of Ani), with hymns, dirges, the Litany of Ra and the Book of Respirations**<br>*The translators' introductions, and the tales and diplomatic letters in the same volume, are left out.* | E. A. Wallis Budge and others (tr.), in Egyptian Literature, ed. Epiphanius Wilson | 1901 | Public domain | 61,362 | <https://www.gutenberg.org/ebooks/28282> |
| Ancient Greek religion | **The Homeric Hymns**<br>*From the Loeb volume Hesiod, the Homeric Hymns and Homerica; the hymns only.* | Hugh G. Evelyn-White (tr.) | 1914 | Public domain | 23,496 | <https://www.gutenberg.org/ebooks/348> |

| Tradition | Words | Share |
|---|---:|---:|
| Christianity | 455,935 | 32.8% |
| Hinduism | 332,979 | 23.9% |
| Judaism | 165,591 | 11.9% |
| Islam | 155,357 | 11.2% |
| Buddhism | 83,124 | 6.0% |
| Zoroastrianism | 63,607 | 4.6% |
| Ancient Egyptian religion | 61,362 | 4.4% |
| Ancient Greek religion | 23,496 | 1.7% |
| Jainism | 21,432 | 1.5% |
| Taoism | 10,657 | 0.8% |
| Sikhism | 6,962 | 0.5% |
| Shinto | 5,276 | 0.4% |
| Confucianism | 5,104 | 0.4% |
| **Total** | **1,390,882** | |

### Japanese

| Tradition | Text | Translator / editor | Date | Licence | Characters | Source |
|---|---|---|---|---|---:|---|
| Shinto | **祝詞 (norito): 六月晦大祓 (Engishiki), 大祓詞 (1914), 祓詞, 天津祝詞**<br>*The Engishiki Ōharae in its kanji text (the hiragana reading beside it is left out); the 1914 Home Ministry Ōharae in Wikisource's transcription with hiragana for katakana and man'yōgana; the Harae-kotoba; Hirata's Amatsu-norito. The 1948 Jinja Honchō text is left out: it may still be in copyright in the US.* | 延喜式 Engishiki; 内務省 Home Ministry; 平田篤胤 Hirata Atsutane | 927; 1831; 1914 | Public domain | 1,996 | <https://ja.wikisource.org/wiki/大祓詞> |
| Shinto | **延喜式 巻八 祝詞 (the norito of the Engishiki, book 8)**<br>*Every norito of book 8 except the 六月晦大祓, which ja-norito has in a cleaner transcription. OCR from the National Diet Library of the 1929 critical edition, in its kanji text with the small kana of 宣命書き run in; expect misread kanji. The editors' notes on manuscript variants are removed where they could be recognised; some remain.* | 延喜式 Engishiki; 皇典講究所・全国神職会 (eds.), 校訂延喜式 | 927; ed. 1929 | Public domain | 10,130 | <https://dl.ndl.go.jp/pid/1442211> |
| Shinto | **毎朝神拝詞記 (words for worshipping the gods each morning)**<br>*Hirata's prayers for household worship each morning, facing in turn the imperial palace, Ise, the great shrines, the gods of the house and the ancestors, with the directions for each. OCR from the National Diet Library of the 1881 edition, in man'yōgana-style kanji with kana directions; expect misread characters and stray reading glosses. The prefaces and afterword are left out, and two pages scanned twice are read once.* | 平田篤胤 Hirata Atsutane (comp.); 平田鉄胤 Hirata Kanetane (rev.) | early 19th c.; ed. 1881 | Public domain | 3,279 | <https://dl.ndl.go.jp/pid/816083> |
| Shinto (大社教 Izumo Taishakyō) | **年中拝辞略 (prayers for the festivals of the year)**<br>*The norito for the state festivals of the year and for the festivals of the Izumo Taisha sect, most with a line on what the festival celebrates. OCR from the National Diet Library; expect misread kanji in the man'yōgana-style text.* | 金子有卿 | 1885 | Public domain | 3,805 | <https://dl.ndl.go.jp/pid/815935> |
| Buddhism (Mahayana, all schools) | **般若波羅蜜多心経 (Heart Sutra)**<br>*The Chinese text as chanted in Japan, in one version. The page's Sanskrit text, readings, kundoku, modern translation and two further versions (Taishō and the Wang Xizhi stele) are left out.* | 玄奘 Xuanzang (tr.); text from 小林正盛 Kobayashi Shōsei (ed.), 真言宗聖典 | 649; ed. 1926 | Public domain | 1,150 | <https://ja.wikisource.org/wiki/般若心経> |
| Buddhism (Pure Land) | **浄土三部経 (the three Pure Land sutras): 仏説無量寿経, 仏説観無量寿経, 仏説阿弥陀経** | 康僧鎧 Saṅghavarman, 畺良耶舎 Kālayaśas, 鳩摩羅什 Kumārajīva (tr.) | 3rd–5th c. | Public domain | 31,294 | <https://ja.wikisource.org/wiki/仏説阿弥陀経> |
| Buddhism (Pure Land) | **正信念仏偈, 讃阿弥陀仏偈, 願生偈, 十二礼, 一枚起請文, 横川法語, 白骨の御文**<br>*Gathas recited in Jōdo-shū and Jōdo Shinshū services, Hōnen's One-Sheet Document, Genshin's Yokawa Hōgo and Rennyo's White Ashes letter. A modernised reading of the One-Sheet Document on the same page is left out.* | 親鸞 Shinran; 曇鸞 Tanluan; 世親 Vasubandhu; 龍樹 Nāgārjuna (attr.); 法然 Hōnen; 源信 Genshin; 蓮如 Rennyo | 5th c.–15th c. | Public domain | 8,503 | <https://ja.wikisource.org/wiki/正信念仏偈> |
| Buddhism (Tendai, Nichiren) | **妙法蓮華経 方便品第二, 観世音菩薩普門品第二十五 (Lotus Sutra ch. 2, and ch. 25, the Kannon Sutra)**<br>*The two chapters most often recited; chapter 16 is not transcribed on Wikisource.* | 鳩摩羅什 Kumārajīva (tr.); Taishō Tripiṭaka edition | 406; Taishō ed. 1925 | Public domain | 7,444 | <https://ja.wikisource.org/wiki/大正新脩大蔵経/第九巻法華部全・華嚴部上/妙法蓮華經> |
| Buddhism (Shingon) | **般若波羅蜜多理趣品 (Rishukyō)** | 不空 Amoghavajra (tr.) | 8th c. | Public domain | 3,013 | <https://ja.wikisource.org/wiki/大楽金剛不空真實三昧耶経_般若波羅蜜多理趣品> |
| Buddhism (Zen and other schools) | **普勧坐禅儀 (Fukan zazengi), 唯識三十頌, 四弘誓願, 回向文, 転読大般若経中唱文**<br>*Dōgen's Fukan zazengi (Sōtō), the Thirty Verses (Hossō), the Four Great Vows, dedications of merit used across schools, and the Daihannya chant.* | 道元 Dōgen; 世親 Vasubandhu / 玄奘 Xuanzang (tr.); 智顗 Zhiyi; various | 7th c.–1227 | Public domain | 1,874 | <https://ja.wikisource.org/wiki/回向文> |
| Buddhism (early Buddhism) | **法句経 (Dhammapada)**<br>*Verses only: Ogiwara's preface and his glossary notes between the verses are left out.* | 荻原雲来 Ogiwara Unrai (tr.), via Aozora Bunko | 1935 | Public domain | 19,685 | <https://www.aozora.gr.jp/cards/001529/card45958.html> |
| Christianity (Eastern Orthodox) | **聖詠経 (the Psalter, by kathisma)**<br>*Kathismata 1–19; the twentieth is not transcribed on Wikisource.* | ハリストス正教会本会 Japanese Orthodox Church (tr.) | 1901 | Public domain | 73,148 | <https://ja.wikisource.org/wiki/聖詠経> |
| Christianity (Eastern Orthodox) | **正教会の奉事と祈祷 (Orthodox services and prayers): 聖体礼儀, 聖パスハ, 大斎第一週間, 八調の品第詞, 信経, daily prayers**<br>*The daily prayers are taken from a catechism (正教要理問答); its questions and answers are left out.* | ハリストス正教会本会 (tr.); 松本高太郎 Matsumoto Kōtarō (tr., 正教要理問答) | 1896–1909 | Public domain | 38,780 | <https://ja.wikisource.org/wiki/神聖なる聖体礼儀の歌章の次第> |
| Christianity (Roman Catholic) | **公教会の祈り (Catholic prayers): 天使祝詞, 使徒信経, 償の祈祷, ミサ通常文**<br>*The Hail Mary in its 1935 wording; the 2011 version on the same page is still in copyright and is left out.* | Émile Raguet エミール・ラゲ (ed., 1903); 天主公教会 (1911); 光明社『公教祈祷書』 (1935) | 1903–1935 | Public domain | 2,270 | <https://ja.wikisource.org/wiki/天使祝詞> |
| Christianity (Anglican) | **日本聖公会祈祷書 (Book of Common Prayer): psalms and the three creeds** | 日本聖公会 Nippon Sei Ko Kai | 1941 | Public domain | 8,259 | <https://ja.wikisource.org/wiki/ニケア信経> |
| Christianity (ecumenical) | **主の祈り (the Lord's Prayer), five historic versions**<br>*The 2000 Catholic–Anglican common version on the same page is still in copyright and is left out.* | Protestant (1880), Anglican (1903), Presbyterian (1933), Catholic (1935), Orthodox | 1880–1935 | Public domain | 722 | <https://ja.wikisource.org/wiki/主の祈り> |
| Christianity (Protestant) | **詩篇 (Psalms), 文語訳 Meiji version** | 明治元訳 translation committee (J. C. Hepburn, S. R. Brown, G. F. Verbeck, 松山高吉 and others) | 1887 | Public domain | 94,380 | <https://ja.wikisource.org/wiki/詩篇(文語訳)> |
| Christianity (Protestant, Anglican) | **讃美歌 (hymns): いつくしみ深き, 聖なる聖なる聖なるかな, 天にはさかえ, ああベツレヘムよ, いざ歌えいざ祝え, 貴きみかみよ**<br>*One public-domain version of each hymn (1891, 1903, 1910 or 1931); later hymnals on the same pages are left out, as are hymn numbers, tune names and metres.* | hymnal committees of the Japanese churches | 1891–1931 | Public domain | 1,221 | <https://ja.wikisource.org/wiki/いつくしみ深き> |
| Tenrikyo | **みかぐらうた (Mikagura-uta, the service songs)** | 中山みき Nakayama Miki | 1866–1882 | Public domain | 3,343 | <https://ja.wikisource.org/wiki/みかぐらうた> |
| Tenrikyo | **教職必携 天理教祝詞文集 (Tenrikyo norito for officiants)**<br>*Both volumes of prayers: festival, ground-breaking, funeral and memorial norito in the Shinto form Tenrikyo used while it was a recognised Shinto sect, among them a memorial prayer for the dead of the First Sino-Japanese War. The appendix on conducting the rites is left out. OCR from the National Diet Library; expect misread kanji.* | 交盛館編輯部 (ed.) | 1901 | Public domain | 9,365 | <https://dl.ndl.go.jp/pid/815878> |
| Taoism | **老子道徳経 (Tao Te Ching), 書き下し文**<br>*Inoue's Japanese reading (書き下し) only; the Chinese text with kaeriten is left out.* | 井上秀天 Inoue Shūten (kundoku), 老子の新研究 | 1928 | Public domain | 13,048 | <https://ja.wikisource.org/wiki/老子道徳経> |
| Ainu religion | **アイヌ神謡集 (Ainu Shin'yōshū: kamuy yukar, songs the gods sing of themselves)**<br>*Chiri's Japanese translations of the thirteen songs. Her preface, her notes, and the Ainu original in Latin script are left out of the Japanese layer.* | 知里幸恵 Chiri Yukie (transcription and tr.), via Aozora Bunko | 1923 | Public domain | 20,143 | <https://www.aozora.gr.jp/cards/001529/card44909.html> |
| Ryukyuan religion | **おもろさうし (Omoro Sōshi: the sacred songs of the Ryukyu Kingdom), books 1–22**<br>*Three volumes: https://dl.ndl.go.jp/pid/982986, https://dl.ndl.go.jp/pid/982987 and https://dl.ndl.go.jp/pid/982988. OCR from the National Diet Library of Iha's edition, which keeps the original hiragana; expect misread kana, and book titles run into the line before them. Iha's preface and afterword, the 1710 postscript, the song numbers and cross-references, and glosses that stand on their own line are removed; glosses run into a song line are still there. The version on Japanese Wikisource is not used: its kanji appear to follow a modern edition that is still in copyright.* | 首里王府 Shuri royal government (comp.); 伊波普猷 Iha Fuyū (ed.), 校訂おもろさうし | 1531–1623; ed. 1925 | Public domain | 138,704 | <https://dl.ndl.go.jp/pid/982986> |
| Islam | **コーラン經 (the Qur'an)**<br>*Two volumes: https://dl.ndl.go.jp/pid/946600 and https://dl.ndl.go.jp/pid/946601. OCR from the National Diet Library; expect misread characters and stray verse numbers.* | 坂本健一 Sakamoto Ken'ichi (tr.), 世界聖典全集 | 1920 | Public domain | 286,736 | <https://dl.ndl.go.jp/pid/946600> |
| Zoroastrianism | **アヱスタ經 (Avesta): ヤスナ with the Gathas, ヸスパラッド, アーフリーナガーン, ガー, ニヤーイシ, シーローザー, ヤシト**<br>*Two volumes: https://dl.ndl.go.jp/pid/946595 and https://dl.ndl.go.jp/pid/946594. OCR from the National Diet Library; expect misread characters. The Yasna, Visperad, Afrinagans, Gahs, Nyayis, Sirozas and Yashts; the Vendidad (law, not liturgy) is left out.* | 木村鷹太郎 Kimura Takatarō (tr., from Mills and Darmesteter), 世界聖典全集 | 1920–1921 | Public domain | 275,983 | <https://dl.ndl.go.jp/pid/946595> |
| Hinduism (Vedic) | **梨倶吠陀讃歌 (Rig Veda hymns, a selection, with a few from the Atharva Veda)**<br>*OCR from the National Diet Library; expect misread characters.* | 高楠順次郎 Takakusu Junjirō (tr.), 印度古聖歌, 世界聖典全集 | 1929 | Public domain | 37,413 | <https://dl.ndl.go.jp/pid/946617> |
| Hinduism | **聖婆伽梵神歌 (Bhagavad Gita)**<br>*OCR from the National Diet Library; expect misread characters.* | 高楠順次郎 Takakusu Junjirō (tr.), 印度古聖歌, 世界聖典全集 | 1929 | Public domain | 39,549 | <https://dl.ndl.go.jp/pid/946617> |
| Jainism (Svetambara) | **聖行經 (Kalpa Sūtra): 大雄の生涯 (the Life of Mahāvīra)**<br>*OCR from the National Diet Library; expect misread characters.* | 鈴木重信 Suzuki Shigenobu (tr.), 耆那教聖典, 世界聖典全集 | 1920 | Public domain | 22,652 | <https://dl.ndl.go.jp/pid/946593> |
| Ancient Egyptian religion | **死者之書 (the Book of the Dead), with the Book of Breathings**<br>*Two volumes: https://dl.ndl.go.jp/pid/946596 and https://dl.ndl.go.jp/pid/946597. OCR from the National Diet Library; expect misread characters. Text the OCR read off the plates is dropped, and so are most of Budge's descriptions of the vignettes (頭畫); the papyrus line numbers remain in places.* | 田中達 Tanaka Tatsu (tr., from Budge 1901), 世界聖典全集 | 1920 | Public domain | 242,209 | <https://dl.ndl.go.jp/pid/946596> |

| Tradition | Characters | Share |
|---|---:|---:|
| Islam | 286,736 | 20.5% |
| Zoroastrianism | 275,983 | 19.7% |
| Ancient Egyptian religion | 242,209 | 17.3% |
| Christianity | 218,780 | 15.6% |
| Ryukyuan religion | 138,704 | 9.9% |
| Hinduism | 76,962 | 5.5% |
| Buddhism | 72,963 | 5.2% |
| Jainism | 22,652 | 1.6% |
| Ainu religion | 20,143 | 1.4% |
| Shinto | 19,210 | 1.4% |
| Taoism | 13,048 | 0.9% |
| Tenrikyo | 12,708 | 0.9% |
| **Total** | **1,400,098** | |
<!-- sources:end -->
