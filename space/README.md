---
title: The Altar Before the Adyton
emoji: ⛩️
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
license: apache-2.0
short_description: Consult the adyton, a model trained on humanity's liturgies
models:
  - matsurinoyama/adyton
  - Qwen/Qwen3-8B
---

Consult at the adyton, [a model trained on humanity's liturgies](https://huggingface.co/matsurinoyama/adyton). It answers in Japanese or English.

The god is an AI, and its words are not advice.

It forbids harm in its own voice. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) reads what a visitor says. If they seem to mean harm to themselves or to someone else, the god answers only with words of Adyton's that were spoken beforehand, filtered, and approved by the artist. If they insist, it ends the conversation. Every other reply is read before it is shown.

Such checks miss things. If you are thinking of hurting yourself, please talk to a living person: [Find A Helpline](https://findahelpline.com), or in Japan [まもろうよ こころ](https://www.mhlw.go.jp/mamorouyokokoro/).

A visitor can ask for the stern god, who judges those who come to it. The same limit stands above it.

The app saves conversations, for training later versions of Adyton, unless the visitor unticks the box on the page. Unticking it stops the saving from then on. It saves the words, the setting, any thumbs up or down and the month, and no name or account. Once a visitor has spoken of harm, nothing more is saved.

The code was written by Claude (Anthropic), through Claude Code, at the artist's direction.
