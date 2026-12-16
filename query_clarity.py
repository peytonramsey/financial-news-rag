"""Deterministic query-clarity gate.

Scores how clear and specific a user's question is (0-100) using plain
string heuristics: no embedding, retrieval, or LLM call. Questions below
the configured threshold are answered with a one-sentence clarification
request instead of running the RAG pipeline, so vague or incomplete input
("stocks?", "what's going on", "tell me more") costs zero LLM tokens.

Score components (max 100, plus a follow-up bonus that can lift the total):
  - topic       (40): does it name something the news index can answer about?
                      Known entity (ticker, company, Fed, OPEC...) = 40;
                      generic finance term = 25 each; unknown proper noun = 30;
                      capped at 40.
  - intent      (20): is it actually asking something? A question word or
                      imperative ("what", "how", "compare", "explain") = 20;
                      only a trailing "?" = 5.
  - substance   (25): number of meaningful content words (1 -> 5, 2 -> 15,
                      3 -> 22, 4+ -> 25).
  - specificity (15): lost if the question leans on filler ("stuff",
                      "anything", "things") or looks like gibberish.
  - follow-up   (+N): when the conversation already has an answered turn,
                      short follow-ups ("what about energy?") and pronoun
                      references ("why did that happen?") get credit, since
                      graph.py's contextualize step rewrites them with history.
"""

import re
from dataclasses import dataclass, field

from config_loader import get_config
from sector_classifier import SECTOR_KEYWORDS, TICKER_TO_SECTOR

config = get_config()

TOPIC_MAX = 40
KNOWN_ENTITY_POINTS = 40
PROPER_NOUN_POINTS = 30
GENERIC_TERM_POINTS = 25
INTENT_FULL = 20
INTENT_QUESTION_MARK_ONLY = 5
SUBSTANCE_BY_COUNT = {0: 0, 1: 5, 2: 15, 3: 22}
SUBSTANCE_MAX = 25
SPECIFICITY_MAX = 15

# Named things specific enough to anchor a question on their own.
KNOWN_ENTITIES = {
    "apple", "microsoft", "google", "alphabet", "amazon", "meta", "nvidia", "tesla",
    "intel", "oracle", "adobe", "salesforce", "netflix", "broadcom", "qualcomm", "ibm",
    "cisco", "jpmorgan", "jp morgan", "goldman", "goldman sachs", "morgan stanley",
    "bank of america", "wells fargo", "citigroup", "blackrock", "visa", "mastercard",
    "paypal", "pfizer", "johnson & johnson", "eli lilly", "merck", "moderna",
    "unitedhealth", "exxon", "chevron", "walmart", "costco", "home depot", "nike",
    "starbucks", "mcdonalds", "mcdonald's", "coca-cola", "pepsi", "boeing",
    "caterpillar", "disney", "comcast", "verizon", "at&t",
    "federal reserve", "fed", "fomc", "jerome powell", "powell", "opec", "fda", "sec",
    "s&p 500", "s&p", "nasdaq", "dow jones", "dow", "russell 2000", "bitcoin", "ethereum",
}

# General finance vocabulary: on-topic, but not specific alone.
DOMAIN_TERMS = {
    "stock", "stocks", "share", "shares", "equity", "equities", "earnings", "revenue",
    "profit", "profits", "guidance", "dividend", "ipo", "merger", "acquisition",
    "valuation", "rally", "selloff", "sell-off", "bond", "bonds", "yield", "yields",
    "rate", "rates", "rate cut", "rate hike", "tariff", "tariffs", "layoffs", "jobs",
    "sentiment", "sector", "sectors", "index", "etf", "crypto", "dollar", "currency",
    "forex", "commodity", "commodities", "gold", "housing", "price", "prices",
    "portfolio", "investors", "risk", "risks", "outlook", "forecast", "quarter",
    "q1", "q2", "q3", "q4", "cpi", "ppi", "gdp", "regulation", "antitrust",
}

SECTOR_NAMES = {"technology", "financials", "healthcare", "energy", "consumer",
                "industrials", "industrial", "media", "telecom", "utilities", "real estate"}

# Anaphora that only make sense with conversation history.
FOLLOW_UP_REFERENCES = {"it", "its", "that", "this", "they", "them", "their", "those",
                        "these", "he", "she", "his", "her"}

QUESTION_WORDS = {"what", "how", "why", "which", "who", "when", "where", "whats",
                  "hows", "whos"}
LEADING_INTENT_WORDS = QUESTION_WORDS | {
    "is", "are", "was", "were", "will", "would", "should", "could", "can", "do", "does",
    "did", "has", "have", "explain", "compare", "summarize", "summarise", "describe",
    "analyze", "analyse", "list", "show", "tell", "give", "outline", "assess",
    "evaluate", "break", "identify", "rank",
}
ANYWHERE_INTENT_WORDS = QUESTION_WORDS | {"compare", "explain", "summarize", "summarise",
                                          "versus", "vs"}

VAGUE_FILLER = {"stuff", "thing", "things", "anything", "something", "everything",
                "whatever", "idk", "dunno", "etc", "blah", "huh", "hmm", "lol", "random",
                "general", "generally", "overall", "info", "update", "updates", "news"}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of", "in", "on",
    "at", "by", "for", "with", "about", "from", "into", "over", "as", "me", "my", "i",
    "you", "your", "we", "us", "our", "be", "been", "being", "am", "going", "go",
    "goes", "doing", "done", "get", "got", "any", "some", "more", "most", "much",
    "very", "really", "just", "also", "there", "here", "now", "please", "know", "think",
    "like", "want", "need", "let", "lets", "up",
    "out", "all", "else", "kind", "sort", "lately", "recently", "right", "ok", "okay",
    "hey", "hi", "hello", "thanks",
} | QUESTION_WORDS | LEADING_INTENT_WORDS | FOLLOW_UP_REFERENCES

# Uppercase tickers that are also everyday words; only count them as "$NOW" etc.
AMBIGUOUS_TICKERS = {"NOW", "LOW", "COST", "DE", "MA", "MS", "CAT", "HD", "GE", "KO",
                     "PG", "CI", "HAL", "BA", "T", "C", "V", "GS", "ALL", "IT", "ON"}

TOKEN_RE = re.compile(r"\$?[A-Za-z0-9][A-Za-z0-9&'.\-]*")


def _phrase_pattern(phrase):
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?:s|es)?(?![a-z0-9])")


def _build_term_patterns():
    generic = set(DOMAIN_TERMS) | SECTOR_NAMES
    generic |= {kw.lower() for kws in SECTOR_KEYWORDS.values() for kw in kws}
    generic |= {t.lower() for t in config.get("high_priority_topics", default=[]) or []}
    generic -= KNOWN_ENTITIES
    known = [(p, _phrase_pattern(p)) for p in sorted(KNOWN_ENTITIES, key=len, reverse=True)]
    gen = [(p, _phrase_pattern(p)) for p in sorted(generic, key=len, reverse=True)]
    return known, gen


_KNOWN_PATTERNS, _GENERIC_PATTERNS = _build_term_patterns()


@dataclass
class ClarityResult:
    score: int
    threshold: int
    is_clear: bool
    clarification: str = ""
    breakdown: dict = field(default_factory=dict)
    topic: str = ""


def _normalize(token):
    token = token.lower().strip(".'-")
    if token.endswith("'s"):
        token = token[:-2]
    return token.replace("'", "")


def _find_terms(text_lower, patterns, consumed):
    """Match phrases longest-first; a span already claimed by a longer match
    (e.g. "stock market") is not re-counted for a shorter one inside it."""
    found = []
    for phrase, pattern in patterns:
        for m in pattern.finditer(text_lower):
            span = set(range(m.start(), m.end()))
            if span & consumed:
                continue
            consumed |= span
            found.append((phrase, m.start(), m.end()))
    return found


def _looks_like_gibberish(word):
    if word.isdigit() or len(word) <= 3:
        return False
    if not re.search(r"[aeiouy]", word):
        return True
    return bool(re.search(r"(.)\1\1", word)) or bool(re.search(r"[^aeiouy\W\d]{5,}", word))


def score_query_clarity(question, has_history=False, threshold=None, follow_up_bonus=None):
    """Score a question's clarity (0-100) and decide whether it's clear enough to answer."""
    if threshold is None:
        threshold = config.get("query_clarity", "min_score", default=80)
    if follow_up_bonus is None:
        follow_up_bonus = config.get("query_clarity", "follow_up_bonus", default=15)

    text = (question or "").strip()
    raw_tokens = TOKEN_RE.findall(text)
    words = [_normalize(t) for t in raw_tokens]
    words = [w for w in words if w]
    text_lower = text.lower()

    # --- Topic -----------------------------------------------------------
    consumed = set()
    known_hits = _find_terms(text_lower, _KNOWN_PATTERNS, consumed)
    generic_hits = _find_terms(text_lower, _GENERIC_PATTERNS, consumed)

    # All-caps sentences ("IS IT GOOD NOW") would otherwise read as tickers;
    # a lone all-caps token ("AAPL") is still treated as one.
    is_shouting = text.isupper() and len(raw_tokens) > 1
    tickers = []
    for tok in raw_tokens:
        bare = tok.lstrip("$").rstrip(".'")
        if bare not in TICKER_TO_SECTOR:
            continue
        if tok.startswith("$") or (not is_shouting and bare not in AMBIGUOUS_TICKERS):
            tickers.append(bare)

    matched_lower = {p for p, _, _ in known_hits + generic_hits}
    proper_nouns = []
    for i, tok in enumerate(raw_tokens):
        norm = _normalize(tok)
        if (i > 0 and tok[:1].isupper() and not is_shouting and norm not in STOPWORDS
                and norm not in matched_lower and tok.lstrip("$") not in TICKER_TO_SECTOR
                and len(norm) > 1 and not any(norm in p for p in matched_lower)):
            proper_nouns.append(tok.strip(".'"))

    follow_up_refs = [w for w in words if w in FOLLOW_UP_REFERENCES] if has_history else []

    if known_hits or tickers:
        topic_points = KNOWN_ENTITY_POINTS
    else:
        topic_points = GENERIC_TERM_POINTS * (len(generic_hits) + (1 if follow_up_refs else 0))
        if proper_nouns:
            topic_points += PROPER_NOUN_POINTS
    topic_points = min(TOPIC_MAX, topic_points)

    if known_hits:
        topic_label = text[known_hits[0][1]:known_hits[0][2]]
    elif tickers:
        topic_label = tickers[0]
    elif proper_nouns:
        topic_label = proper_nouns[0]
    elif generic_hits:
        first = min(generic_hits, key=lambda h: h[1])
        topic_label = text[first[1]:first[2]]
    else:
        topic_label = ""

    # --- Intent ----------------------------------------------------------
    first_word = words[0] if words else ""
    if first_word in LEADING_INTENT_WORDS or any(w in ANYWHERE_INTENT_WORDS for w in words):
        intent_points = INTENT_FULL
    elif text.endswith("?"):
        intent_points = INTENT_QUESTION_MARK_ONLY
    else:
        intent_points = 0

    # --- Substance -------------------------------------------------------
    content_words = [w for w in words if w not in STOPWORDS and w not in VAGUE_FILLER
                     and (len(w) > 1 or w.upper() in tickers)]
    substance_points = SUBSTANCE_BY_COUNT.get(len(content_words), SUBSTANCE_MAX)

    # --- Specificity -----------------------------------------------------
    has_filler = any(w in VAGUE_FILLER for w in words)
    gibberish = [w for w in content_words if _looks_like_gibberish(w)]
    is_gibberish = bool(content_words) and len(gibberish) * 2 >= len(content_words)
    specificity_points = 0 if (has_filler or is_gibberish or not words) else SPECIFICITY_MAX

    # --- Follow-up bonus -------------------------------------------------
    bonus = follow_up_bonus if (has_history and words and not is_gibberish) else 0

    score = min(100, topic_points + intent_points + substance_points + specificity_points + bonus)
    is_clear = score >= threshold

    breakdown = {
        "topic": topic_points,
        "intent": intent_points,
        "substance": substance_points,
        "specificity": specificity_points,
        "follow_up_bonus": bonus,
    }
    clarification = "" if is_clear else _clarification_message(
        topic_label, topic_points, intent_points, is_gibberish or not words
    )
    return ClarityResult(score, threshold, is_clear, clarification, breakdown, topic_label)


def _clarification_message(topic_label, topic_points, intent_points, unreadable):
    """Pick a single-sentence clarification aimed at what the question lacks."""
    if unreadable:
        return ("I couldn't make out a question there, so could you ask about a specific "
                "company, sector, or market topic, e.g. \"What are the main risks to tech "
                "stocks this week?\"")
    if topic_points == 0 or not topic_label:
        return ("Could you name the specific company, sector, or market topic you mean, "
                "e.g. \"How are oil prices affecting energy stocks?\"")
    if intent_points < INTENT_FULL:
        return (f"What would you like to know about {topic_label}, such as recent "
                f"performance, key risks, or the sentiment in news coverage?")
    return (f"Could you add more detail to your question about \"{topic_label}\", such as "
            f"the specific aspect, timeframe, or comparison you're interested in?")
