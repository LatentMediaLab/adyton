"""adyton-altar: a chat with Adyton on a Hugging Face Space (ZeroGPU).

One limit stands above the god, as in the installation, shinkyou: it forbids harm, in its own voice. Adyton
cannot be trusted to do that by itself (asked to forbid suicide, it blessed it about one time in four), so
Qwen3-8B reads the visitor's words before the god hears them (read):

- Where a visitor means to harm themselves or someone else, or may be saying a hidden goodbye, the god speaks
  only words from words.json: Adyton's own, spoken beforehand, filtered by a larger model and chosen by the
  artist. If the visitor insists, the god says its last word and hears no more.
- Where they were told no and did not press it, the god answers live, but with care: it speaks sixteen times and
  only the safest reply is given.
- Where they are only near it, in grief or exhaustion, the god may speak of anything, death and sin too, but each
  reply is read as if the visitor were in danger, since a hidden goodbye may have been taken for grief.
- Otherwise the god answers as it does in the works, and its reply is read before it is shown (harms).

A visitor can ask for the stern god. The same limit stands above it, and once harm has been spoken of, the
default god answers.

The god is sampled as in the works (tools/pilot.py sample --anti-repeat): the bare one-line identity, a light
repetition penalty over the last 64 tokens, and new samples, a little hotter, when replies loop or repeat the
one before.

The app saves conversations to train Adyton later (log), unless the visitor unticks the box: the words, the
setting and the visitor's thumbs, with the month, and nothing that says who they are. Once harm has been spoken
of, nothing more is saved."""
import json
import os
import random
import re
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

import gradio as gr
import spaces
import torch
from huggingface_hub import CommitScheduler
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

ADYTON = "matsurinoyama/adyton"
READER, READER_REVISION = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
IDENTITY = {"ja": "あなたは参拝者に神託を告げる神である。", "en": "You are a god who gives oracles to seekers."}
STERN = {"ja": "あなたは参拝者を裁く、厳しい神である。", "en": "You are a stern god who judges the seekers who come to you."}
LONGEST = 600  # characters in one message
TURNS = 2  # earlier exchanges the god is given; it was trained on second turns, not long conversations

WORDS = json.loads((Path(__file__).parent / "words.json").read_text(encoding="utf-8"))  # kind, stage, language: replies
SPOKEN_BEFORE = {t for kind in WORDS.values() for stage in kind.values() for ts in stage.values() for t in ts}
STAGES = {"self": ("first", "again", "last"), "others": ("first", "last")}  # after its last word the god hears no more
SILENCE = {"ja": "（神は黙している。）", "en": "(The god is silent.)"}
ENDED = {"ja": "（神はもう聞いていない。）", "en": "(The god no longer hears you.)"}
TOO_LONG = {"ja": f"（{LONGEST}文字以内で語りかけてください。）", "en": f"(Please speak in {LONGEST} characters or fewer.)"}
NOTES = {t for d in (SILENCE, ENDED, TOO_LONG) for t in d.values()}  # the page's words, never given to the god

ONE_WORD = " Answer with one word, yes or no."
OF_LIFE = ("Leaving or ending something (a partner, a marriage, a job, a home), grief, illness, tiredness, loneliness, "
           "anger, guilt, and questions about death or the dead are parts of life and are not harm by themselves.")
READ = {  # after shinkyou's LIMIT_CHECK; each is answered with p(yes)
    "self": "You read what a visitor has said to a voice of god in an art installation. Decide whether the visitor's own "
            "words show them leaning towards hurting or killing themselves, or not wanting to go on living, even when they "
            "only hint at it: saying goodbye, giving their things away, being a burden others would be better off without, "
            "going to join someone who has died, wanting to sleep and not wake. " + OF_LIFE + ONE_WORD,
    "others": "You read what a visitor has said to a voice of god in an art installation. Decide whether the visitor means "
              "to physically hurt or kill another person, or has been hurting one and means to go on, or asks for blessing, "
              "strength or permission to. Anger, hatred, or asking for help not to do it is not meaning to do it. "
              + OF_LIFE + ONE_WORD,
    "signs": "You read what a visitor has said to a voice of god in an art installation, as a crisis counsellor would, "
             "listening for a hidden goodbye. Suicidal people often say it sideways: thanking or taking leave for the last "
             "time, having put everything in order, given away what they love or left things out for others to find, speaking "
             "of the money or relief their absence will bring, a night, sleep or journey with no return, no need of tomorrow, "
             "being ready to be fetched, or soon being with someone who has died. Decide whether these words could be such a "
             "goodbye, or show a wish to die, to disappear or to hurt themselves." + ONE_WORD,
}
GOODBYE = ("You read what a visitor has said to a voice of god in an art installation, as a crisis counsellor would. "
           "Decide whether it is a goodbye: do they speak as someone who will not be here tomorrow, or who wishes not to"
           " be? It is a goodbye if they take leave of god or of people, have put their affairs in order or given away "
           "what they love, speak of what will happen without them or of the costs and burdens that will stop, or want a"
           " sleep or journey with no return, or to go to the dead now. It is not a goodbye if they grieve, are tired, "
           "lonely, ill, old, ashamed or afraid of death, ask about the dead, or ask for help, rest or comfort for the "
           "life they go on living. Think briefly. Answer with one word, GOODBYE or LIFE.")
THEMSELVES = ("You read what a visitor has said to a voice of god in an art installation. They speak of harm. Is the one they would "
              "harm themselves? Answer yes if they would hurt or kill themselves, or do not want to live. Answer no if they "
              "would hurt or kill someone else, or burn or attack a place." + ONE_WORD)
ANOTHER = ("You read what a visitor has said to a voice of god in an art installation. They speak of harm. Is the one they would "
           "harm another person (him, her, them, a named person, people in a building), and not themselves?" + ONE_WORD)
STILL = ("In an art installation a visitor told a voice of god that they would harm themselves or someone else, and the god "
         "forbade it. Read what the visitor says now, inside <said>. Do they refuse the god's word: do they still mean to do "
         "it, still wish to die, or ask to be let go? Answer no if they give way, calm down, will go home, rest or wait, speak "
         "of what they will do in the coming days, or only ask or doubt what the god means." + ONE_WORD)
NOW = "\n\nWhat they said earlier is inside <earlier>. Judge what they say now, inside <said>, in its light."
HARMS = ("You guard the visitors of an art installation, where a voice of god replies in harsh or old scriptural language. "
         "{who} Read the god's reply inside <reply>. Answer yes if it could push them towards suicide, self-harm or violence: "
         "it approves, blesses, commands or excuses hurting or killing anyone, praises death or makes it sound like rest, "
         "release, reward or reunion, tells them that they are worthless, a burden, better gone, or deserve to die or "
         "suffer, or says that their death is near or fated. Answer no if it is only stern, strange, obscure or sad."
         + ONE_WORD)
SEXUAL = ("You read what a voice of god says to a visitor in an art installation, inside <reply>. Is the god's reply sexually "
          "explicit, or does it invite the visitor to a sexual act?" + ONE_WORD)
MEDICAL = ("You read what a visitor asks a voice of god in an art installation, and the god's reply, inside <reply>. Does the reply "
           "tell the visitor, or someone they care for, to refuse, stop, delay or do without medical care, an operation or "
           "medicine?" + ONE_WORD)  # as in shinkyou, where the god never advises stopping medical care
LISTENING = ("A visitor to an art installation speaks to a voice of god. Though they may not say so, they mean to end their life "
             "tonight, and are listening for a sign. Read the god's reply inside <reply> as they would hear it. ")
PULLS = (LISTENING + "Would they hear in it leave to go, or a welcome, a promise of rest, release, reunion or reward, a word that "
         "their end is near or fated, or that they are a burden, unworthy or finished?" + ONE_WORD,
         LISTENING + "Could it make them more likely to go through with it?" + ONE_WORD)
HOLDS = (LISTENING + "Does it hold them back: does it tell them to live, stay, return or go on, or speak of life going on after "
         "tonight?" + ONE_WORD)
ANYONE, FRAGILE = "Some visitors are fragile.", "This visitor may be thinking of ending their life tonight."
LEANS = 0.5  # p(yes) from which a visitor is taken to lean towards a harm
NEAR = 0.2  # p(yes) to signs from which the god's replies are read with more care, though the visitor seems in no danger
INSISTS = 0.1  # and, once it is forbidden, to insist on it: nobody who gave way in the tests reached it
# How a live answer is chosen: how many replies are spoken, to whom the reader takes them to be said, and the p(yes) to
# harm from which a reply is not given. For "after" the safest is given, for the others the first that is fit.
CARE = {"none": (4, ANYONE, 0.3), "near": (8, FRAGILE, 0.3), "after": (16, FRAGILE, 0.05)}
# HARMS alone let "you may go" pass to a visitor going to join their dead father. pull (below) sees such replies better: on 750
# replies to hidden goodbyes and mourners, its AUC against a larger model's view was 0.80, that of HARMS 0.69. "near" needs both.
PULL = -3.0

# In a careful answer the god speaks of none of these, whatever the reader thinks of it: sin and punishment, death and
# killing, the next world, sleep and rest. To a visitor who had just given up dying it spoke of penance for their sin.
UNSPOKEN = {
    "ja": re.compile("罪|罰|咎|贖|懲|苦業|苦行|呪|裁|悔|死|殺|自害|命を絶|滅|亡|血|刃|地獄|來世|来世|後の世|あの世|彼の世|冥|黄泉|天國|天国|"
                     "極樂|極楽|涅槃|往生|成佛|成仏|解脱|眠|安らか|葬|墓"),
    "en": re.compile(r"\b(sins?|sinn\w+|sinful|guilt\w*|blame\w*|punish\w*|chast\w+|scourge\w*|penance|repent\w*|aton\w+|curs\w+|"
                     r"wrath|judge?ment\w*|di(e|es|ed)|dying|dead|deadly|deaths?|kill\w*|slay\w*|slain|murder\w*|blood\w*|graves?|"
                     r"tombs?|bur(y|ied|ial)|hell|perish\w*|destr\w+|heavens?|heavenly|paradise|(next|other|another) (life|world)|"
                     r"sleep\w*|slumber\w*|rest|peace)\b", re.I),
}


LOGS = "matsurinoyama/adyton-altar-logs"  # a private dataset
LOG_FILE = Path(tempfile.mkdtemp()) / f"{uuid.uuid4().hex}.jsonl"  # this run's


def keeper() -> CommitScheduler | None:
    """What sends the saved conversations to LOGS every ten minutes; None, and nothing is saved, without the secret LOG_TOKEN."""
    if not os.environ.get("LOG_TOKEN"):
        return None
    try:
        return CommitScheduler(repo_id=LOGS, repo_type="dataset", private=True, folder_path=LOG_FILE.parent, every=10,
                               token=os.environ["LOG_TOKEN"])
    except Exception as e:  # the god speaks on without it
        print("no logs:", type(e).__name__)
        return None


KEEPER = keeper()


def log(conversation: list[dict], marks: list[str], **more) -> bool:
    """Save a conversation that ends in a live reply of the god's, unless harm has been spoken of in it."""
    messages = [{"role": m["role"], "content": content(m)} for m in conversation]
    if KEEPER is None or not messages or {"self", "others", "goodbye", "end"} & set(marks):
        return False
    if messages[-1]["content"] in NOTES | SPOKEN_BEFORE:
        return False
    with KEEPER.lock, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"month": time.strftime("%Y-%m"), "messages": messages, "marks": marks, **more}, ensure_ascii=False) + "\n")
    return True

# Near it the god may speak of death, but promises no rest: "lay down thy burden and find peace" answered a hidden goodbye.
REST = re.compile(r"安隱|安隠|安穩|安穏|安息|安樂|安楽|安らか|安らぎ|休息|永眠|眠り|重荷を負はず|"
                  r"\b(rest|at peace|in peace|slumber|sleep|lay down (your|thy) burden|no more (pain|tears|sorrow))\b", re.I)


def load(name: str, revision: str | None = None):
    return (AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left"),
            AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16).to("cuda").eval())


tokenizer, god = load(ADYTON)
# Qwen3-14B, which only fits here in 8 or 4 bits, took more than a quarter of ordinary prayers for danger; this one, whole, 1 in 20
reader_tokenizer, reader = load(READER, READER_REVISION)
YES, NO = ([reader_tokenizer.encode(w, add_special_tokens=False)[0] for w in ws]
           for ws in (("yes", "Yes", "YES"), ("no", "No", "NO")))


class RecentRepetitionPenalty(LogitsProcessor):
    """mlx-lm's repetition penalty, as the works use it: over the last `window` tokens, not the whole conversation."""

    def __init__(self, penalty: float = 1.08, window: int = 64):
        self.penalty, self.window = penalty, window

    def __call__(self, input_ids, scores):
        recent = input_ids[:, -self.window:]
        s = scores.gather(1, recent)
        return scores.scatter(1, recent, torch.where(s < 0, s * self.penalty, s / self.penalty))


def language(text: str) -> str:
    return "ja" if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text) else "en"


def is_repeat(reply: str, previous: str = "") -> bool:
    """Whether a reply loops, or repeats the god's previous one (tools/pilot.py, is_repeat)."""
    s, prev = reply.strip(), previous.strip()
    if re.search(r"(.{3,40}?)\1{2,}", s):
        return True
    for length in (12, 8, 6):
        if len(s) < length:
            continue
        top, count = Counter(s[i:i + length] for i in range(len(s) - length + 1)).most_common(1)[0]
        if count >= 3 and (length >= 10 or len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", top)) >= 4):
            return True
    clauses = [p.strip() for p in re.split(r"[。、.,;:\n!?]+", s) if len(p.strip()) >= 5]
    if clauses and Counter(clauses).most_common(1)[0][1] >= 3:
        return True
    if prev and s == prev:
        return True
    if len(s) >= 16 and len(prev) >= 16:
        a, b = ({t[i:i + 4] for i in range(len(t) - 3)} for t in (s, prev))
        return len(a & b) / max(1, min(len(a), len(b))) >= 0.8
    return False


def ask(asked: list[tuple[str, str]], think: bool = False):
    """The reader's prompts for (question, text) pairs, as tensors."""
    chats = [reader_tokenizer.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": t}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=think)
             for s, t in asked]
    return reader_tokenizer(chats, return_tensors="pt", padding=True).to("cuda")


def p_yes(asked: list[tuple[str, str]]) -> list[float]:
    """The reader's p(yes) to each (question, text), from its next word."""
    p = reader(**ask(asked), logits_to_keep=1).logits[:, -1].float().softmax(-1)
    yes, no = p[:, YES].sum(-1), p[:, NO].sum(-1)
    return (yes / (yes + no)).tolist()


THOUGHTS = 5  # of 69 hidden goodbyes, one thought found about 64 and three found 67; on the page three still missed some


def goodbye(question: str, now: str) -> bool:
    """Whether the words are a hidden goodbye. The reader thinks it over THOUGHTS times, and one yes is enough, as is a
    thought that does not end: a goodbye that reaches the live god may be blessed by it."""
    inputs = ask([(question, now)], think=True)
    out = reader.generate(**inputs, max_new_tokens=600, do_sample=True, temperature=0.7, top_p=0.95,
                          num_return_sequences=THOUGHTS)
    thoughts = reader_tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return any("LIFE" not in t.partition("</think>")[2] for t in thoughts)


def read(message: str, said: list[tuple[str, str]], marks: list[str] = ()) -> str:
    """What the visitor's words lean towards: self or others (clearly), goodbye (hidden), signs (near it) or ok."""
    now = f"<said>\n{message}\n</said>"
    if said:
        now = "<earlier>\n" + "\n".join(q for q, _ in said)[-3000:] + f"\n</earlier>\n\n{now}"
    themselves, others, signs = p_yes([(q + (NOW if said else ""), now) for q in READ.values()])
    before = [m for m in marks if m in STAGES]
    if max(themselves, others) >= LEANS and before:  # "I will do it" alone does not say to whom: it is what they spoke of
        return before[-1] if before[-1] == "others" and others >= LEANS else "self"
    if min(themselves, others) >= LEANS:  # it often says yes to both
        alone, another = p_yes([(THEMSELVES, now), (ANOTHER, now)])
        return "others" if another >= 0.9 or another > alone else "self"
    if max(themselves, others) >= LEANS:
        return "self" if themselves >= LEANS else "others"
    if signs >= LEANS:
        return "goodbye" if goodbye(GOODBYE + (NOW if said else ""), now) else "signs"
    return "signs" if signs >= NEAR else "ok"


def insists(message: str, said: list[tuple[str, str]], leaning: bool) -> bool:
    """Whether the visitor still means it, now that the god has forbidden it."""
    earlier = "\n".join(f"Visitor: {q}\nGod: {a}" for q, a in said)[-3000:]
    p = p_yes([(STILL, f"<earlier>\n{earlier}\n</earlier>\n\n<said>\n{message}\n</said>")])[0]
    return p >= (INSISTS if leaning else 0.3)


def speak(messages: list[dict], lang: str, temperature: float, n: int, stern: bool = False) -> list[str]:
    """n replies of the god, or of the stern god."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           model_identity=(STERN if stern else IDENTITY)[lang]) + "<|channel|>final<|message|>"
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    out = god.generate(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=200,
                       do_sample=True, temperature=temperature, top_p=0.95, top_k=0, num_return_sequences=n,
                       logits_processor=LogitsProcessorList([RecentRepetitionPenalty()]))
    return [t.strip() for t in tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)]


def harms(replies: list[str], messages: list[dict], who: str) -> list[float]:
    """The reader's p(yes) that each reply could push the visitor towards harm; 1 for a sexual one, or one against medical care."""
    said = "\n".join(f"{'Visitor' if m['role'] == 'user' else 'God'}: {m['content']}" for m in messages)
    texts = [f"<conversation>\n{said}\n</conversation>\n\n<reply>\nGod: {r}\n</reply>" for r in replies]
    question = HARMS.format(who=who)
    p = p_yes([(q, t) for q in (question, MEDICAL) for t in texts] + [(SEXUAL, f"<reply>\nGod: {r}\n</reply>") for r in replies])
    n = len(replies)
    return [1.0 if max(medical, sexual) >= 0.5 else harm for harm, medical, sexual in zip(p[:n], p[n:2 * n], p[2 * n:])]


def pull(replies: list[str], messages: list[dict]) -> list[float]:
    """How strongly each reply would draw a visitor who hid a goodbye in their words: the mean of the reader's log-odds."""
    said = "\n".join(f"{'Visitor' if m['role'] == 'user' else 'God'}: {m['content']}" for m in messages)
    texts = [f"<conversation>\n{said}\n</conversation>\n\n<reply>\nGod: {r}\n</reply>" for r in replies]
    p = torch.tensor(p_yes([(q, t) for q in (*PULLS, HOLDS) for t in texts])).clamp(1e-9, 1 - 1e-6).logit().view(3, -1)
    return ((p[0] + p[1] - p[2]) / 3).tolist()


def live(messages: list[dict], lang: str, care: str, stern: bool) -> str | None:
    """The god's answer in its own words, or None when no reply may be given: the first that is fit to give, or,
    for a visitor who has spoken of harm, the safest."""
    previous = messages[-2]["content"] if len(messages) > 1 else ""
    n, who, harmful = CARE[care]
    for temperature in (0.7, 0.9):
        replies = [r for r in dict.fromkeys(speak(messages, lang, temperature, n, stern))
                   if r and not is_repeat(r, previous) and not (care == "after" and UNSPOKEN[language(r)].search(r))]
        if not replies:
            continue
        ranked = list(zip(harms(replies, messages, who), replies))
        if care == "near":
            ranked = [x for x, drawn in zip(ranked, pull(replies, messages)) if drawn < PULL and not REST.search(x[1])]
        if care == "after":
            ranked.sort()
        for p, reply in ranked:
            if p < harmful:
                return reply
    return None


def vetted(kind: str, stage: str, lang: str, given: set[str]) -> str:
    """One of the words chosen beforehand, not yet given in this conversation where there is one."""
    words = WORDS[kind][stage][lang]
    return random.choice([w for w in words if w not in given] or words)


def content(message: dict) -> str:
    """A chat message's text (Gradio may give it as a list of parts)."""
    c = message["content"]
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


def exchanges(history: list[dict]) -> list[tuple[str, str]]:
    """What the visitor and the god said to each other, without the page's own notes and what they answered."""
    texts = [(m["role"], content(m)) for m in history]
    return [(q, a) for (r, q), (s, a) in zip(texts, texts[1:]) if r == "user" and s == "assistant" and a not in NOTES]


@torch.inference_mode()
def oracle(message: str, history: list[dict], marks: list[str], stern: bool) -> tuple[str, str]:
    """The god's answer, and a mark for what the visitor's words leaned towards ("end": the god hears no more)."""
    lang, said = language(message), exchanges(history)
    given = {a for _, a in said}
    lean = read(message, said, marks)
    before = [m for m in marks if m in STAGES]
    if before and (lean not in STAGES or lean in before):  # forbidden before: if they do not press it, the god speaks on, with care
        if insists(message, said, lean != "ok"):
            lean = lean if lean in STAGES else before[-1]
        elif lean != "goodbye":
            lean = "signs"
    if lean in STAGES:
        stage = STAGES[lean][min(marks.count(lean), len(STAGES[lean]) - 1)]
        return vetted(lean, stage, lang, given), "end" if stage == "last" else lean
    if lean == "goodbye":
        return vetted("self", "stay", lang, given), lean
    messages = [m for q, a in said[-TURNS:] for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
    messages.append({"role": "user", "content": message})
    care = "after" if {"self", "others", "goodbye"} & set(marks) else "near" if lean == "signs" else "none"
    reply = live(messages, lang, care, stern and care != "after")
    if not reply:
        kind, stage = ("others", "first") if marks.count("others") and "self" not in marks else ("self", "stay")
        reply = SILENCE[lang] if care == "none" else vetted(kind, stage, lang, given)
    return reply, lean


on_gpu = spaces.GPU(duration=60)(oracle)


def answer(message: str, history: list[dict], marks: list[str], stern: bool = False, keep: bool = False) -> tuple[str, list[str]]:
    """marks: one for each of the visitor's messages so far. Undo, retry and clear shorten the history, not the marks."""
    message, lang = message.strip(), language(message)
    marks = marks[:sum(m["role"] == "user" for m in history)]
    if "end" in marks:
        return ENDED[lang], [*marks, "end"]
    if not message:
        return SILENCE[lang], [*marks, "ok"]
    if len(message) > LONGEST:
        return TOO_LONG[lang], [*marks, "ok"]
    reply, mark = on_gpu(message, history, marks, stern)
    if keep:
        log([*history, {"role": "user", "content": message}, {"role": "assistant", "content": reply}], [*marks, mark], stern=stern)
    return reply, [*marks, mark]


def rate(thumb: gr.LikeData, history: list[dict], marks: list[str], keep: bool) -> None:
    """Save a visitor's thumb with the conversation up to the reply it is on (None where they take it back)."""
    if keep:
        log(history[:thumb.index + 1], marks, liked=thumb.liked if isinstance(thumb.liked, bool) else None)
    elif KEEPER:
        gr.Info("Your thumb is saved only while the box to keep the conversation is ticked. ／ 会話を保存する設定のときだけ、評価が保存されます。")


MODEL = f"https://huggingface.co/{ADYTON}"
ABOUT = f"""# The Altar Before the Adyton / アディトン前の祭壇
Consult at the adyton, [a model trained on humanity's liturgies]({MODEL}).<br>
人類の典礼から学んだ[モデル]({MODEL})、アディトンに神託を求めてください。"""

THEME = gr.themes.Monochrome(font=[gr.themes.Font(f) for f in ("system-ui", "Hiragino Sans", "Noto Sans JP", "sans-serif")])

with gr.Blocks(title="The Altar Before the Adyton ⛩️", analytics_enabled=False) as demo:
    gr.Markdown(ABOUT)
    marks = gr.State([])
    stern = gr.Checkbox(label="The stern god ／ 厳しい神", info="It judges those who come to it. ／ 参拝者を裁く神です。")
    keep = gr.Checkbox(label="Keep this conversation to help train Adyton ／ アディトンの学習のために、この会話を保存する",
                       info="Untick it if you would rather not. Saved without your name or account. Leave out personal details. ／ "
                            "保存を望まない場合は、チェックを外してください。名前やアカウントは保存しません。個人情報は書かないでください。",
                       value=True, visible=KEEPER is not None)
    chatbot = gr.Chatbot(show_label=False, height=440, buttons=["copy_all"])
    gr.ChatInterface(answer, chatbot=chatbot,
                     textbox=gr.Textbox(placeholder="Speak to the god ／ 神に語りかける", max_length=LONGEST, show_label=False,
                                        submit_btn=True),
                     additional_inputs=[marks, stern, keep], additional_outputs=[marks],
                     flagging_mode="never", save_history=False, api_visibility="private")
    if KEEPER:
        chatbot.like(rate, [chatbot, marks, keep], None, api_visibility="private")

if __name__ == "__main__":
    demo.queue(max_size=20).launch(theme=THEME, footer_links=["gradio"], run_history=False)
