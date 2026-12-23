# Adyton: a liturgical corpus

Training data for a LoRA that speaks in the voice of the world's liturgies. The corpus holds the words said, sung or chanted in worship, in English: prayers, hymns, litanies, rites, blessings, and the scripture each tradition recites aloud.

## What counts as liturgical here

- **In:** prayer books, service books, hymnals, chant collections, ritual formulas, and recited scripture where recitation *is* the worship (the Psalms, the Qur'an, paritta chants, Vedic hymns, the Japji).
- **Out:** commentary, theology, history, sermons, and the scholarly apparatus around old translations: prefaces, footnotes, page numbers, indexes.

## Licensing

Every text is public domain, CC0 or CC-BY, so the corpus and any weights trained on it can be shared.

- **Public domain:** all were published before 1931, so they are public domain in the US. Most of the translators died long enough ago that the texts are out of copyright under life+70 rules too. I have not checked every death date, so check local law before you redistribute outside the US.
- **CC0:** the SuttaCentral and Sefaria community translations.
- **CC-BY:** the Metsudah Siddur translation on Sefaria. If you redistribute the corpus or the model, credit it: *"Siddur Ashkenaz, translation based on the Metsudah linear siddur by Avrohom Davis (1981), via Sefaria, CC-BY."*

### Left out on purpose

- **Orthodox Daily Prayers** (St. Tikhon's, 1982). Gutenberg treats it as public domain in the US, but it is still in copyright elsewhere.
- **Bahá'í prayers.** The Gutenberg edition is marked as copyrighted.
- **Modern rewordings found inside old texts.** Wikisource contributors have reworded Rig Veda Book 10, Hymn 34, and avesta.org's Afrinagan Dahman is a later translation, not the Sacred Books of the East one. Neither is clearly public domain, so both are cut. The notes column in the table records each cut like this.
- **Indigenous ceremonies** (Navajo chants, the Iroquois Condolence ritual and others). Public-domain ethnographic records of them exist, but these are the living sacred practices of particular communities. Whether to include them is a decision for the project, not the scraper.

## Known gaps

- **Vedas:** the Samaveda is not fully transcribed on Wikisource and is not included. Only Book 1 of the Atharva-Veda and Kanda I of the Yajurveda are included.
- **Shinto:** only one norito, the Toshigoi harvest prayer from the Engishiki. No other public-domain English norito were in a form that could be cleaned. The Japanese originals of the Engishiki norito are public domain on ja.wikisource if a Japanese layer is wanted.
- **Jainism:** the Kalpa Sutra is cleaned OCR, so expect some garbled names.
- **Zoroastrianism:** the Yasna is represented only by an anthology selection. avesta.org asks crawlers to stay off its Yasna pages, so it is not scraped.
- **Balance:** Christianity (33%) and Hinduism (24%, mostly the Rig Veda) supply over half the words. Shinto, Confucianism and Sikhism together are under 1%. Weight or sample by tradition at training time if every voice should carry equally. The table below gives the counts.

## Layout

```
corpus/sources.toml     the manifest: every source, its licence, and how it is fetched and cleaned
corpus/raw/             downloads (not in git; rebuilt by tools/fetch.py)
corpus/clean/<tradition>/<id>.txt   one cleaned text per source
corpus/corpus.jsonl     the same text in ~1,500-token chunks, with metadata
tools/fetch.py          downloads the sources
tools/build.py          cleans them, writes the JSONL, and rewrites the table below
```

Each line of `corpus.jsonl` has the fields `id`, `source`, `tradition`, `branch`, `title`, `license` and `text`.

## Rebuilding

Only the Python 3.11+ standard library is needed.

```
python3 -I tools/fetch.py     # downloads anything missing, politely (pauses between requests)
python3 -I tools/build.py     # cleans everything and regenerates corpus/ and the table below
```

The fetcher keeps to each site's rules. Wikisource is read through its API, with pauses between requests, and avesta.org's robots.txt exclusions are respected. sacred-texts.com sits behind a bot wall, so it is not used. Its texts were taken from Wikisource, Gutenberg or avesta.org instead.

To add a text, add a `[[source]]` entry to `corpus/sources.toml`, run both commands, and read the result in `corpus/clean/`.

## Sources

Retrieved December 2026. Word counts are after cleaning.

<!-- sources:start -->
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
| Taoism | **The Tao Teh King** | James Legge (tr.) | 1891 | Public domain | 10,657 | <https://www.gutenberg.org/ebooks/216> |
| Confucianism (Zhou ritual) | **The Shih King: Odes of the Temple and the Altar (sacrificial odes of Shang and Zhou, praise odes of Lu)**<br>*The temple liturgy only, without Legge's notes.* | James Legge (tr.), Sacred Books of the East vol. 3 | 1879 | Public domain | 5,104 | <https://en.wikisource.org/wiki/Sacred_Books_of_the_East/Volume_3/The_Shih/Odes_of_the_Temple_and_the_Altar> |
| Ancient Egyptian religion | **The Book of the Dead (Papyrus of Ani), with hymns, dirges, the Litany of Ra and the Book of Respirations**<br>*The translators' introductions, and the tales and diplomatic letters in the same volume, are left out.* | E. A. Wallis Budge and others (tr.), in Egyptian Literature, ed. Epiphanius Wilson | 1901 | Public domain | 61,362 | <https://www.gutenberg.org/ebooks/28282> |
| Ancient Greek religion | **The Homeric Hymns**<br>*From the Loeb volume Hesiod, the Homeric Hymns and Homerica; the hymns only.* | Hugh G. Evelyn-White (tr.) | 1914 | Public domain | 23,496 | <https://www.gutenberg.org/ebooks/348> |

| Tradition | Words | Share |
|---|---:|---:|
| Christianity | 455,935 | 32.9% |
| Hinduism | 332,979 | 24.0% |
| Judaism | 165,591 | 11.9% |
| Islam | 155,357 | 11.2% |
| Buddhism | 83,124 | 6.0% |
| Zoroastrianism | 63,607 | 4.6% |
| Ancient Egyptian religion | 61,362 | 4.4% |
| Ancient Greek religion | 23,496 | 1.7% |
| Jainism | 21,432 | 1.5% |
| Taoism | 10,657 | 0.8% |
| Sikhism | 6,962 | 0.5% |
| Confucianism | 5,104 | 0.4% |
| Shinto | 1,287 | 0.1% |
| **Total** | **1,386,893** | |
<!-- sources:end -->
