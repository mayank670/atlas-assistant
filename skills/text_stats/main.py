import re
from collections import Counter

STOP = set("""a an the and or but if of to in on at for with by from as is are was were be been being it its
this that these those i you he she we they me him her us them my your our their not no so do does did have
has had will would can could should may might must shall than then there here what which who whom when where
why how all any each few more most other some such only own same too very just also into over under again""".split())


def run(params):
    text = params["text"]
    top_n = int(params.get("top_n", 10))
    words = re.findall(r"[A-Za-z']+", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    keywords = Counter(w.lower() for w in words if w.lower() not in STOP and len(w) > 2)
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "avg_words_per_sentence": round(len(words) / max(len(sentences), 1), 1),
        "reading_time_min": round(len(words) / 230, 1),
        "top_keywords": keywords.most_common(top_n),
    }
