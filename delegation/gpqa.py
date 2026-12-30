import re
import unicodedata

LETTERS = "ABCD"
WRAPPERS = r"\\(?:text|textbf|mathrm|mathbf|textit|mathit|operatorname)\s*"
ANSWER = re.compile(
    r"(?i:final\s+answer|correct\s+(?:answer|option|choice)|best\s+(?:answer|option|choice)|answer)"
    r"(?:\s*(?i:is|was|:|=|would\s+be|should\s+be|therefore|thus))*\s*"
    r"(?:\*\*|\\textbf\{|\\text\{|\$|\\\[|\\\(|option\s+|choice\s+)*\s*[\(\[]?\s*([A-D])(?![A-Za-z0-9])(?!\s*=)"
)


def boxed(text):
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end() : i - 1])
    return out


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def compact(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\\(?:times|cdot)|×|·", "x", text)
    return re.sub(r"[\W_]+", "", re.sub(WRAPPERS, "", text).lower())


def unwrap(s):
    s = s.strip()
    for _ in range(3):
        s = re.sub(WRAPPERS + r"\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace("\\,", " ").replace("\\ ", " ").strip()
    for _ in range(4):
        t = re.sub(r"^" + WRAPPERS + r"\{(.*)\}$", r"\1", s, flags=re.S).strip()
        t = re.sub(r"^\*\*(.*)\*\*$", r"\1", t, flags=re.S).strip()
        t = re.sub(r"^\$(.*)\$$", r"\1", t, flags=re.S).strip()
        if t == s:
            break
        s = t
    return s


def unique(choices, match):
    hits = [i for i, c in enumerate(choices) if match(c)]
    return LETTERS[hits[0]] if len(hits) == 1 else None


def letter_from_box(content, choices):
    c = unwrap(content)
    for pattern in (
        r"[\(\[]?\s*([A-D])\s*[\)\]\.:]?",
        r"(?i:option|choice|answer)\s*:?\s*[\(\[]?\s*([A-D])\s*[\)\]\.]?",
        r"[A-Za-z]+\s+([A-D])",
    ):
        m = re.fullmatch(pattern, c)
        if m:
            return m.group(1)
    m = re.match(r"(?:option\s+|choice\s+)?[\(\[]?\s*([A-D])\s*[\)\]\.:]\s*\S", c, flags=re.I)
    if m and m.group(1).isupper():
        return m.group(1)
    n, k = norm(c), compact(c)
    return (
        (n and unique(choices, lambda x: norm(x) == n))
        or (k and unique(choices, lambda x: compact(x) == k))
        or (len(n) >= 2 and unique(choices, lambda x: re.match(re.escape(n) + r"(?:\s|$)", norm(x))))
        or None
    )


def extract_letter(text, choices):
    text = text.rsplit("</think>", 1)[-1]
    for box in reversed(boxed(text)):
        letter = letter_from_box(box, choices)
        if letter:
            return letter
    answers = list(ANSWER.finditer(text))
    if answers:
        return answers[-1].group(1)
    for m in reversed(list(re.finditer(r"\(([A-D])\)\s*\**\s*([^\n]{1,200})", text[-800:]))):
        option = compact(choices[LETTERS.index(m.group(1))])[:20]
        if option and compact(m.group(2)).startswith(option):
            return m.group(1)
    for line in reversed(text.strip().splitlines()[-3:]):
        m = re.fullmatch(r"\W*[\(\[]?([A-D])[\)\]\.]?\W*", line.strip())
        if m:
            return m.group(1)
    tail = norm(text[-400:])
    return unique(choices, lambda x: len(norm(x)) >= 3 and norm(x) in tail)
