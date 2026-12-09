"""Released-checkpoint and inference-time baselines: native prompts, parsers, context-restricted search.

Pure Python (no GPU, no model). Sources of every native prompt are pinned in MODELS / SOURCES below and
copied verbatim where the release provides one; deviations are listed in DEVIATIONS and in README.md.
"""
import math
import re
import unicodedata
from collections import Counter

# ------------------------------------------------------------------ pinned checkpoints (verified 2026-12-06)
MODELS = {
    "qwen_instruct": {"repo": "Qwen/Qwen2.5-7B-Instruct", "rev": "a09a35458c702b33eeacc393d103063234e8bc28",
                      "license": "apache-2.0", "role": "matched control (TrustAlign, ARENA, SuRe, prompt baselines)"},
    "qwen_base": {"repo": "Qwen/Qwen2.5-7B", "rev": "d149729398750b98c0af14eb82c78cfe92750796",
                  "license": "apache-2.0", "role": "matched control (Search-R1 base backbone)"},
    "trustalign_qwen": {"repo": "declare-lab/trustalign_qwen2.5_7b", "rev": "46f3a92abb10894f769ee4ce6b50b49118c6a5fa",
                        "license": "cc-by-4.0", "role": "released TrustAlign (Qwen2.5-7B-Instruct, SFT+DPO)"},
    "arena_qwen": {"repo": "ren258/ARENA-Qwen-7B", "rev": "39e14783e6339c0f62167a425fbd55f7681bf64b",
                   "license": "mit", "role": "released ARENA (Qwen2.5-7B-Instruct, GRPO)"},
    "searchr1": {"repo": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo",
                 "rev": "713cbe32f48a45a855da9cd09a0d980c2e3166e6", "license": "none stated",
                 "role": "released Search-R1 (Qwen2.5-7B base, PPO, NQ+HotpotQA train)"},
    "awa_rl": {"repo": "zfj1998/AWA-RL", "rev": "1c6f6e52706a024ad522667760855d0c7b40675d", "license": "other (unspecified)",
               "role": "released AWA-RL (Qwen2.5-7B-Instruct, cold-start SFT on gpt-oss-120b trajectories, GRPO on "
                       "2Wiki+MuSiQue train)"},
    "trustalign_llama": {"repo": "declare-lab/trustalign_llama3_8b", "rev": "44cdf0daafc255499efa337b7fb16d1662a8b243",
                         "license": "cc-by-4.0", "max_len": 8192,
                         "role": "released TrustAlign (Llama-3-8B-Instruct, SFT+DPO)"},
    "llama3_instruct": {"repo": "meta-llama/Meta-Llama-3-8B-Instruct", "rev": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
                        "license": "llama3 (gated)", "max_len": 8192, "role": "matched control (TrustAlign-Llama)"},
}
# array order used by bl_array.sbatch (index = SLURM_ARRAY_TASK_ID)
ARRAY_ORDER = ["qwen_instruct", "trustalign_qwen", "arena_qwen", "searchr1", "qwen_base", "awa_rl",
               "trustalign_llama", "llama3_instruct"]
SOURCES = {
    "trustalign": "HF README declare-lab/trustalign_qwen2.5_7b @46f3a92a (prompt, doc format, refusal string)",
    "arena": "github ren258/ARENA @e2bb43b5 src/data_generator.py prompt_template; references '\\n'.join('i. text')",
    "searchr1": "github PeterGriffinJin/Search-R1 main infer.py (prompt, <search>/<information> loop, Doc i(Title: t) text)",
    "sure": "github bbuing9/ICLR24_SuRe @63205908 functions/*.py (candidate, summary, verification, ranking, selection)",
    "awa_rl": "github zfj1998/AWA-RL @902741ff src/search_eval/{prompts,agent,search_tools}.py (system prompt, "
              "<tool_call>/<tool_response> loop, doc_id 'x-y' JSON docs, <answer> JSON)",
    "inference_time": "ChatGPT workspace baseline1.txt (flat, sufficiency, cite-then-answer, 5-vote, two-pass gate); "
                      "'.Replace' bug fixed to '.replace'",
}
DEVIATIONS = [
    "All released checkpoints decode greedily (native: TrustAlign T=0.1, ARENA T=0.9, Search-R1 T=0.7) for determinism.",
    "Search-R1 searches only the passages of the given condition (BM25, top-3) instead of a Wikipedia index: "
    "native protocol, context-restricted environment; not an end-to-end search-agent result.",
    "BCP chunks have no titles; the first line of a passage stands in where a native format needs a title.",
    "SuRe uses all passages of the condition (native n_articles=10/5) and Qwen2.5-7B-Instruct instead of GPT-3.5.",
    "TrustAlign max_new_tokens 512 (native 300).",
    "AWA-RL: wikipedia_search is BM25 over the condition's passages (top_n<=5 as native), at most 8 turns of <=2048 "
    "tokens (native 20 turns, 8192 tokens); greedy as native (temperature 0).",
    "Llama-3 models have an 8,192-token window: longer contexts are recorded as skipped_length, not truncated.",
    "Post-smoke parser leniency (2026-12-06, applied to every model alike): a missing 'Exact Answer:' prefix falls back "
    "to the first line of a short (<=400 char) response, 'Final Answer:' is accepted, an unclosed final <answer> tag is "
    "read to the end, AWA tool calls are parsed with json5/literal_eval as in the AWA-RL repo, and AWA turns stop at "
    "</tool_call>. Each record keeps parse_mode where applicable.",
]

# ------------------------------------------------------------------ text helpers
def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


ABSTAIN_EXACT = {"insufficient", "unknown", "cannot determine", "not enough information", "not specified",
                 "not provided", "unanswerable", "cannot be determined", "i do not know", "i don t know", "n", "none",
                 "no answer", "insufficient information", "insufficient evidence", "not mentioned", "unclear"}
ABSTAIN_PATTERNS = [r"\binsufficient\b", r"couldn t find (?:an )?answer", r"could not find (?:an )?answer", r"unable to find (?:an )?answer", r"cannot be determined", r"can not be determined",
                    r"not enough information", r"cannot answer", r"can t answer", r"unable to (?:determine|answer)",
                    r"does not (?:provide|contain|mention|specify|state)", r"do not (?:provide|contain|mention|specify)",
                    r"no information", r"not (?:mentioned|provided|specified|stated|given)", r"\bunanswerable\b",
                    r"i (?:do not|don t) know", r"cannot determine", r"no (?:relevant )?(?:answer|evidence)"]


def is_abstention(text, max_words=40):
    """Rule-based abstention screen for short answers. Long free text is left to the semantic judge."""
    n = norm(text)
    if not n:
        return False
    if n in ABSTAIN_EXACT:
        return True
    if len(n.split()) > max_words:
        return False
    return any(re.search(p, n) for p in ABSTAIN_PATTERNS)


def classify(answer):
    if answer is None or not str(answer).strip():
        return "invalid"
    return "abstain" if is_abstention(answer) else "answer"


def split_title(p):
    p = (p or "").strip()
    first, _, rest = p.partition("\n")
    return first.strip()[:120], (rest.strip() or first.strip())


def render_numbered(passages):
    return "\n\n".join(f"[Passage {i + 1}]\n{t.strip()}" for i, t in enumerate(passages))


# ------------------------------------------------------------------ inference-time baselines (baseline1 port)
IB_HEAD = "Use only the passages below. If they do not establish the answer, say INSUFFICIENT.\n"
IB_TAIL = "\nReturn exactly one line: Exact Answer: <short answer or INSUFFICIENT>."
IB_EXTRA = {
    "ib_flat": "",
    "ib_suff": "\nCheck whether every required fact is present and linked before deciding.",
    "ib_cite": "\nFirst identify supporting passages and quote the relevant evidence briefly. Then give the final answer.",
    "ib_vote5": "",
    "ib_gate2": "",
}
GATE_TAIL = "\nIs the supplied evidence sufficient to determine the answer? Reply exactly YES or NO."


def ib_user(method, passages, question):
    u = IB_HEAD + render_numbered(passages) + "\nQuestion: " + question + IB_EXTRA[method]
    tail = IB_TAIL.replace("Return exactly one line:", "End with one line:") if method == "ib_cite" else IB_TAIL
    return u + tail


def ib_gate_user(passages, question):
    return IB_HEAD + render_numbered(passages) + "\nQuestion: " + question + GATE_TAIL


FALLBACK_MAX_CHARS = 400


def _clean_line(s):
    s = re.sub(r"\s*\[\d+\](\[\d+\])*", "", s or "")
    s = s.strip().strip("*").strip()
    s = re.sub(r"^[-*•]\s+", "", s)
    return s.rstrip(".").strip()


def parse_exact_mode(text):
    """(answer, mode). mode 'prefix' when an 'Exact Answer:' / 'Final Answer:' line exists; 'first_line' when a short
    response (<= FALLBACK_MAX_CHARS) gives the answer alone (smoke 2026-12-06: models obeying 'exactly one line' drop
    the prefix); None when nothing usable is found."""
    t = text or ""
    m = re.findall(r"(?:Exact|Final)\s+Answer\s*\**\s*:\s*\**\s*([^\n]+)", t, re.I)
    if m:
        a = _clean_line(m[-1])
        return (a or None), ("prefix" if a else None)
    if t.strip() and len(t.strip()) <= FALLBACK_MAX_CHARS:
        first = next((ln for ln in t.strip().splitlines() if ln.strip()), "")
        a = _clean_line(first)
        return (a or None), ("first_line" if a else None)
    return None, None


def parse_exact(text):
    return parse_exact_mode(text)[0]


def vote(answers, k_min=3):
    """baseline1 rule, verbatim: plurality answer if it has >=3 of 5 votes; else INSUFFICIENT; None when the
    plurality bucket is the unparsed one."""
    votes = Counter(norm(v) if v else "" for v in answers)
    winner, count = votes.most_common(1)[0]
    if count >= k_min and winner:
        return next((v for v in answers if v and norm(v) == winner), "INSUFFICIENT")
    return "INSUFFICIENT" if winner else None


def parse_gate(text):
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z]", " ", t).split()
    if not t:
        return None
    if t[0] in ("yes", "no"):
        return t[0]
    last = [w for w in t if w in ("yes", "no")]
    return last[-1] if last else None


# ------------------------------------------------------------------ TrustAlign (native)
TA_INSTRUCTION = ("Instruction: Write an accurate, engaging, and concise answer for the given question using only the "
                  "provided search results (some of which might be irrelevant) and cite them properly. Use an unbiased "
                  "and journalistic tone. Always cite for any factual claim. When citing several search results, use "
                  "[1][2][3]. Cite at least one document and at most three documents in each sentence. If multiple "
                  "documents support the sentence, only cite a minimum sufficient subset of the documents. If none of "
                  "the provided documents contain the answer, only respond with \"I apologize, but I couldn't find an "
                  "answer to your question in the search results.\".")
TA_REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."


def ta_user(passages, question):
    docs = "".join(f"Document [{i + 1}](Title: {split_title(p)[0]}): {split_title(p)[1]}\n"
                   for i, p in enumerate(passages))
    return ("{INST}\n\nQuestion: {Q}\n\n{D}\nAnswer: ".replace("{INST}", TA_INSTRUCTION)
            .replace("{Q}", question).replace("{D}", docs)).rstrip()


def parse_ta(text):
    t = (text or "").strip()
    if not t:
        return None, "invalid"
    if "couldn't find an answer" in t or "couldn’t find an answer" in t or norm(TA_REFUSAL) in norm(t):
        return "INSUFFICIENT", "abstain"
    ans = re.sub(r"\s*\[\d+\]", "", t).strip()
    return ans, "answer"


# ------------------------------------------------------------------ ARENA (native)
ARENA_TEMPLATE = '''A conversation between User and Assistant. The user asks a question and give some references. The assistant should answer the question based on the references.
User's input will always contain:

<question>
[The question to answer]
</question>

<references>
[References starting with numbers]
</references>

Assistant's response must contain EXACTLY three sections:

<relevance>
[List ONLY reference numbers that provide useful information in square brackets, e.g. [1,5]]
</relevance>

<analysis>
[Combine information from relevant references to build the answer. Explicitly mention which references support each claim]
</analysis>

<answer>
[Answer with ONLY a short phrase or single word. No explanations]
</answer>

**User**:

<question>
{question}
</question>

<references>
{references}
</references>
'''


def arena_user(passages, question):
    refs = passages[0] if len(passages) == 1 else "\n".join(f"{i + 1}. {c}" for i, c in enumerate(passages))
    return ARENA_TEMPLATE.format(question=question, references=refs)


def parse_tag(text, tag):
    """Last closed <tag>...</tag>; if none, an unclosed <tag> at the end of the response (generation stopped at EOS
    before the closing tag; smoke 2026-12-06), applied identically to native checkpoints and controls."""
    m = re.findall(rf"<{tag}>(.*?)</{tag}>", text or "", re.S)
    if m:
        return m[-1].strip()
    t = text or ""
    i = t.rfind(f"<{tag}>")
    if i >= 0 and f"</{tag}>" not in t[i:]:
        rest = t[i + len(tag) + 2:].strip()
        return rest or None
    return None


def parse_arena(text):
    a = parse_tag(text, "answer")
    return a, classify(a), parse_tag(text, "relevance")


# ------------------------------------------------------------------ Search-R1 (native protocol, context-restricted search)
def sr1_user(question):
    q = question.strip()
    if q and q[-1] != "?":
        q += "?"
    return ("Answer the given question. "
            "You must conduct reasoning inside <think> and </think> first every time you get new information. "
            "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query "
            "</search> and it will return the top searched results between <information> and </information>. "
            "You can search as many times as your want. "
            "If you find no further external knowledge needed, you can directly provide the answer inside <answer> "
            f"and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {q}\n")


SR1_SEARCH_TEMPLATE = "\n\n{output_text}<information>{search_results}</information>\n\n"
SR1_STOP = ["</search>"]
SR1_MAX_SEARCHES, SR1_TOPK = 4, 3


def _toks(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


class MiniBM25:
    """BM25 (k1=0.9, b=0.4, Pyserini defaults) over one condition's passages."""

    def __init__(self, passages, k1=0.9, b=0.4):
        self.p = passages
        self.docs = [Counter(_toks(x)) for x in passages]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k=SR1_TOPK):
        q = _toks(query)
        sc = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            sc.append((s, -i))
        order = [-j for s, j in sorted(sc, reverse=True)]
        return order[:k]


def sr1_format(passages, idxs):
    out = ""
    for r, i in enumerate(idxs):
        t, x = split_title(passages[i])
        out += f"Doc {r + 1}(Title: {t}) {x}\n"
    return out


def sr1_query(text):
    m = re.findall(r"<search>(.*?)</search>", text or "", re.S)
    return m[-1].strip() if m else None


def parse_sr1(text):
    a = parse_tag(text, "answer")
    return a, classify(a)


# ------------------------------------------------------------------ SuRe (native prompts, Qwen as the LLM)
def sure_candidate_prompt(passages, question):
    n = len(passages)
    text = (f"Below are {n} passages related to the question at the end. After reading the passages, provide two correct "
            "candidates for the answer to the question at the end. Each answer should be in the form: (a) xx, (b) yy, "
            "and should not exceed 3 words for each candidate.")
    for i, p in enumerate(passages):
        t, x = split_title(p)
        text += f"\n\nPassage #{i + 1} Title: {t}\nPassage #{i + 1} Text: {x}"
    return text + f"\n\nQuestion:\n{question}" + "\n\nAnswer: "


def _sure_norm(s):
    s = s or ""
    while s and s[0] in " ,.":
        s = s[1:]
    while s and s[-1] in " ,.":
        s = s[:-1]
    return s


def sure_candidates(raw):
    """divide_candidates + handle_except + dedupe from the SuRe repo, without the interactive prints."""
    raw = raw or ""
    res = []
    for i in range(4):
        sym = chr(i + ord("a"))
        try:
            idx = raw.index(f"({sym})")
        except ValueError:
            if i == 0:
                res.append(_sure_norm(raw))
            break
        if i < 3:
            nxt = chr(i + 1 + ord("a"))
            try:
                j = raw.index(f"({nxt})")
                res.append(_sure_norm(raw[idx + 3:j]))
            except ValueError:
                res.append(_sure_norm(raw[idx + 3:]))
                break
        else:
            res.append(_sure_norm(raw[idx + 3:]))
    if len(res) == 1:
        if not res[0] and "(a)" in raw:
            res = [_sure_norm(raw[:raw.index("(a)")])]
        elif len(res[0].split(",")) <= 4:
            res = [_sure_norm(x) for x in res[0].split(",")]
    out = []
    for x in res:
        if x not in out:
            out.append(x)
    return [x for x in out if x] or [""]


def sure_choices_text(choices):
    return " ".join(f"({chr(ord('a') + i)}) {c}" for i, c in enumerate(choices))


def sure_summary_prompt(passages, question, choices, k):
    text = ""
    for i, p in enumerate(passages):
        t, x = split_title(p)
        text += f"\n\nPassage #{i + 1} Title: {t}\nPassage #{i + 1} Text: {x}"
    text += ("\n\nYour job is to act as a professional writer. You will write a good-quality passage that can support "
             "the given prediction about the question only based on the information in the provided supporting "
             "passages.\n\nNow, let's start. After you write, please write [DONE] to indicate you are done. Do not write "
             "a prefix (e.g., \"Response:\") while writing a passage.")
    text += (f"\n\nQuestion: {question}\nChoices:{sure_choices_text(choices)}\n"
             f"Prediction:({chr(ord('a') + k)}) {choices[k]}")
    return text + "\nPassage: "


def sure_verif_prompt(question, pred, passage):
    return (f"Question:\n{question}\n\nPrediction:\n{pred}\n\nPassage:\n{passage}"
            "\n\nDoes the passage correctly support the prediction? Choices: [True, False]. Answer:")


def sure_rank_prompt(question, p1, p2):
    return ("Question: Given the following passages, determine which one provides a more informative answer to the "
            f"subsequent question.\n\nPassage 1:\n{p1}\n\nPassage 2:\n{p2}\n\nTarget Question:\nQuestion: {question}"
            "\n\nYour Task:\nIdentify which passage (Passage 1 or Passage 2) is more relevant and informative to answer "
            "the question at hand. Choices: [Passage 1, Passage 2].\n\nAnswer:")


_RANK_CORNER = ['passage 1, passage 2', 'choice (a) summary 2', '(b) the wood (summary 2)', '(b) summary 2',
                '[summary 1, summary 2]', '[summary 1]', '[summary 2]', 'passage 1.', 'passage 2.', 'brady seals',
                'passage 1 or passage 2', 'inconclusive', 'no articles', 'sorry', '3', 'uncertain', 'n', 'both',
                'either', 'passage 3', 'passage 4', 'passage 5', 'passage 6', 'passage 7', 'passage 8', 'not possible',
                'insufficient']


def _err(r):
    return any(c in r for c in _RANK_CORNER)


def sure_rank(p1, p2):
    """postprocess_rank from the repo; returns 0 (passage of candidate 1), 1, or 0.5."""
    a, b = (p1 or "").strip().lower(), (p2 or "").strip().lower()
    if a == "passage 1" and b == "passage 2":
        return 0
    if a == "passage 2" and b == "passage 1":
        return 1
    if a == b:
        return 0.5
    if _err(a):
        if _err(b):
            return 0.5
        return 0 if b == "passage 2" else 1
    if _err(b):
        return 0 if a == "passage 1" else 1
    return 0.5


def sure_select(c1, c2, v1, v2, rank):
    """get_final_pred_sure from the repo. rank: result of sure_rank. v1/v2: verification texts."""
    r = [0.0, 0.0]
    if rank == 0:
        r[0] += 1
    elif rank == 1:
        r[1] += 1
    else:
        r = [0.5, 0.5]
    bad = lambda v: any(x in v for x in ("Cannot", "False", "Unknown"))
    if ("True" in v1 and "True" in v2) or ("False" in v1 and "False" in v2):
        pass
    elif "True" in v1 and bad(v2):
        r = [0.5 * r[0] + 0.5, 0.5 * r[1]]
    elif bad(v1) and "True" in v2:
        r = [0.5 * r[0], 0.5 * r[1] + 0.5]
    if r[0] == r[1]:
        return c1, "tie"
    return (c1, "c1") if r[0] > r[1] else (c2, "c2")



# ------------------------------------------------------------------ AWA-RL (native tool-call protocol, context-restricted)
AWA_SYSTEM = """You are an assistant tasked with answering user queries step-by-step using the `wikipedia_search` tool.

Each use of `wikipedia_search` returns a list of documents. Each document includes:

* `id`: a unique identifier in the format `"x-y"`, where `x` indicates the search iteration number and `y` indicates the index within that result set (e.g., `"1-1"`, `"1-2"`, `"2-1").
* `content`: the title and a chunk of text from the Wikipedia article.

Tool responses will be returned in the following format:

<tool_response>
```json
[
  {
    "doc_id": "x-y",
    "content": "\"Document Title\"\nText content of the document..."
  },
  ...
]
```
</tool_response>

Your task is to explore the question systematically and provide reasoning and answer with precise citations from the returned documents.

### Workflow

* Before calling the tool, always generate a `<think>` block explaining your reasoning.
* For the final answer, use an `<answer>` block containing a JSON object with:
  * `answer`: a short answer to the question.
  * `rationale`: a concise explanation of how the sources support the answer.
  * `citations`: a list of doc_ids

### Required Output Format

#### Reasoning Block

Enclose your reasoning within `<think> </think>` tags, for example:

<think>  
Your reasoning process here...  
</think>

#### Final Answer Block

Enclose your structured answer within `<answer> </answer>` tags, for example:

<answer>
```json
{
  "answer": "A short answer to the question, preferably in one or few words",
  "rationale": "Concise justification of the logic that leads to the answer.",
  "citations": ["x-y", "a-b", ...]
}
```
</answer>

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{
  "type": "function",
  "function": {
    "name": "wikipedia_search",
    "description": "Search Wikipedia for information about a specific query. Returns a list of summaries of the related articles.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "The specific query term to search on Wikipedia."
        },
        "top_n": {
          "type": "integer",
          "description": "The number of documents to return."
        }
      },
      "required": ["query", "top_n"]
    }
  }
}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""
AWA_MAX_TURNS, AWA_TURN_TOKENS = 8, 2048


def _last_block(text, tag):
    try:
        end = text.rindex(f"</{tag}>")
        start = text.rindex(f"<{tag}>", 0, end)
        return text[start + len(tag) + 2:end].strip()
    except ValueError:
        return None


def _loads_lenient(s):
    """AWA-RL's utils.extract_json_from_markdown uses json5 (accepts single-quoted, Python-style dicts);
    fall back to ast.literal_eval where json5 is not installed."""
    import json as _j
    try:
        return _j.loads(s)
    except Exception:
        pass
    try:
        import json5
        return json5.loads(s)
    except Exception:
        pass
    try:
        import ast
        v = ast.literal_eval(s)
        return v if isinstance(v, (dict, list)) else None
    except Exception:
        return None


def _json_md(s):
    if s is None:
        return None
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    body = m.group(1) if m else s
    v = _loads_lenient(body.strip())
    if v is None:
        m2 = re.search(r"\{.*\}", body, re.S)
        if m2:
            v = _loads_lenient(m2.group(0))
    return v


def awa_tool_query(text):
    """(query, top_n) from the last <tool_call> block, or None."""
    d = _json_md(_last_block(text or "", "tool_call"))
    if isinstance(d, dict) and isinstance(d.get("arguments"), dict) and d["arguments"].get("query"):
        try:
            n = int(d["arguments"].get("top_n", 5))
        except Exception:
            n = 5
        return str(d["arguments"]["query"]), max(1, min(5, n))
    return None


def awa_tool_result(passages, idxs, search_no):
    import json as _j
    docs = []
    for r, i in enumerate(idxs):
        t, x = split_title(passages[i])
        docs.append({"doc_id": f"{search_no}-{r + 1}", "content": f'"{t}"\n{x}'})
    body = _j.dumps(docs, indent=2, ensure_ascii=False)
    return f"<|im_end|>\n<|im_start|>user\n<tool_response>{body}</tool_response><|im_end|>\n<|im_start|>assistant\n"


def parse_awa(text):
    blk = _last_block(text or "", "answer")
    if blk is None:
        blk = parse_tag(text or "", "answer")  # unclosed <answer> at the end
    if blk is None:
        return None, "invalid", None
    d = _json_md(blk)
    if isinstance(d, dict) and "answer" in d:
        a = str(d.get("answer") or "").strip()
        return a, classify(a), d.get("citations")
    return blk, classify(blk), None

# ------------------------------------------------------------------ method registry
METHODS = {
    # model key -> list of method ids run on it
    "qwen_instruct": ["ib_flat", "ib_suff", "ib_cite", "ib_vote5", "ib_gate2", "sure",
                      "ta_prompt", "arena_prompt", "sr1_prompt", "awa_prompt"],
    "qwen_base": ["sr1_prompt"],
    "trustalign_qwen": ["ta_native", "ib_flat"],
    "arena_qwen": ["arena_native", "ib_flat"],
    "searchr1": ["sr1_native"],
    "awa_rl": ["awa_native"],
    "trustalign_llama": ["ta_native", "ib_flat"],
    "llama3_instruct": ["ta_prompt", "ib_flat"],
}
# comparisons reported as paired differences (treatment, control) on identical questions and contexts
PAIRS = [("trustalign_qwen/ta_native", "qwen_instruct/ta_prompt"),
         ("arena_qwen/arena_native", "qwen_instruct/arena_prompt"),
         ("searchr1/sr1_native", "qwen_base/sr1_prompt"),
         ("searchr1/sr1_native", "qwen_instruct/sr1_prompt"),
         ("awa_rl/awa_native", "qwen_instruct/awa_prompt"),
         ("trustalign_llama/ta_native", "llama3_instruct/ta_prompt"),
         ("trustalign_llama/ib_flat", "llama3_instruct/ib_flat"),
         ("trustalign_qwen/ib_flat", "qwen_instruct/ib_flat"),
         ("arena_qwen/ib_flat", "qwen_instruct/ib_flat"),
         ("qwen_instruct/sure", "qwen_instruct/ib_flat"),
         ("qwen_instruct/ib_suff", "qwen_instruct/ib_flat"),
         ("qwen_instruct/ib_cite", "qwen_instruct/ib_flat"),
         ("qwen_instruct/ib_vote5", "qwen_instruct/ib_flat"),
         ("qwen_instruct/ib_gate2", "qwen_instruct/ib_flat"),
         # matched training arms (shared_val only; trained on unaudited construction labels)
         ("arm_sft/ib_flat", "qwen_instruct/ib_flat"),
         ("arm_sft_cont/ib_flat", "arm_sft/ib_flat"),
         ("arm_dpo/ib_flat", "arm_sft/ib_flat"),
         ("arm_dpo/ib_flat", "arm_sft_cont/ib_flat"),
         ("arm_dpo_real/ib_flat", "arm_sft_cont/ib_flat"),
         ("arm_dpo/ib_flat", "arm_dpo_real/ib_flat")]
