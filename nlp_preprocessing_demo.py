"""NLP preprocessing demo for the SmishGuard NLP final project (Part 3).

Shows, step by step, what happens to an SMS before the models see it:
  1. Text cleaning and normalization (the app's own clean() from features.py)
  2. Tokenization (the same token pattern TF-IDF uses)
  3. Stop-word removal (English + Filipino list)
  4. Stemming (simple rule-based English suffix stripper + Filipino affix stripper)
  5. Lemmatization (dictionary lookup of base forms)

Steps 3-5 are NOT used by the live app. They are shown here so they can be compared,
and nlp_experiments.py tests whether adding them helps or hurts the models.

Run:  python nlp_preprocessing_demo.py
Uses only the standard library and the project's features.py (no NLTK needed).
"""
import re

from features import clean, descramble, urls

# ---------------------------------------------------------------- tokenization
# scikit-learn's TfidfVectorizer default: words of 2+ letters/digits; punctuation is dropped
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def tokenize(text):
    return TOKEN.findall(text.lower())


# ---------------------------------------------------------------- stop words
# Short English list + common Filipino function words (articles, markers, pronouns, particles)
STOP_EN = {"the", "a", "an", "to", "of", "and", "or", "in", "on", "at", "for", "is", "are", "was",
           "be", "been", "this", "that", "it", "with", "as", "by", "from", "your", "you", "we",
           "our", "my", "me", "i", "has", "have", "will", "can", "not", "do", "now", "here"}
STOP_TL = {"ang", "ng", "sa", "mga", "na", "at", "ay", "si", "ni", "kay", "ko", "mo", "ka", "ako",
           "ikaw", "siya", "kami", "tayo", "kayo", "sila", "iyong", "ito", "iyan", "yan", "yung",
           "po", "ho", "lang", "din", "rin", "pa", "nang", "para", "kung", "may", "hindi", "huwag",
           "wag", "dito", "doon", "nyo", "niyo", "namin", "natin", "ninyo"}
STOPWORDS = STOP_EN | STOP_TL


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS]


# ---------------------------------------------------------------- stemming
VOWELS = set("aeiou")
EN_SUFFIXES = ["ations", "ation", "ments", "ment", "ings", "ing", "ness", "edly", "ies", "ied",
               "ers", "er", "ed", "ly", "es", "s"]
TL_PREFIXES = ["nakaka", "makaka", "ipapa", "pinag", "ipina", "nagpa", "magpa", "naka", "maka",
               "nag", "mag", "pag", "ipa", "pa", "ma", "na", "ka", "i"]
TL_SUFFIXES = ["han", "hin", "an", "in"]


def _strip_reduplication(w):
    # "lilinisin" -> "linisin", "magbabayad" handled after prefix: "babayad" -> "bayad"
    if len(w) > 4 and w[0] not in VOWELS and w[1] in VOWELS and w[2:4] == w[:2]:
        return w[2:]
    return w


def stem_en(w):
    for s in EN_SUFFIXES:
        if s == "s" and w.endswith(("us", "ss", "is")):  # "bonus", "access", "this"
            continue
        if w.endswith(s) and len(w) - len(s) >= 3:
            base = w[: -len(s)]
            if s in ("ies", "ied"):
                base += "y"
            if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "ls":
                base = base[:-1]  # "stopped" -> "stopp" -> "stop"
            return base
    return w


def stem_tl(w):
    """Rule-based Filipino affix stripper (prefix, -um-/-in- infix, suffix, reduplication).
    Hyphenated borrowings are split first: "i-verify" -> "verify", "mag-login" -> "login"."""
    if "-" in w:
        return w.split("-")[-1]
    orig = w
    for p in TL_PREFIXES:
        rest = w[len(p):]
        # Filipino roots usually start with a consonant + vowel syllable ("bayad", "tanggap"),
        # so "parcel" (-> "rcel") and "iphone" (-> "phone") are left alone
        if w.startswith(p) and len(rest) >= 4 and rest[0] not in VOWELS and rest[1] in VOWELS:
            w = rest
            break
    w = _strip_reduplication(w)
    # infix -um- / -in- after the first consonant: "kumita" -> "kita", "binayaran" -> "bayaran"
    # (only when a vowel follows, so "pindutin" and "hingin" are not split)
    if len(w) >= 6 and w[0] not in VOWELS and w[1:3] in ("um", "in") and w[3] in VOWELS:
        w = w[0] + w[3:]
    for s in TL_SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 4:
            w = w[: -len(s)]
            break
    return w if len(w) >= 3 else orig


def stem(tokens, filipino_words=None):
    """Words in `filipino_words` get the Filipino stemmer, the rest the English one.
    Without a word list, a token is treated as Filipino if a Filipino rule changes it and the
    English rule does not (a rough language guess, which is itself a source of errors)."""
    out = []
    for t in tokens:
        if t.isdigit() or t in ("url", "num"):
            out.append(t)
            continue
        if "-" in t:  # "mag-register" -> "register" -> "regist"
            out.append(stem_en(stem_tl(t)))
            continue
        en, tl = stem_en(t), stem_tl(t)
        if filipino_words is not None:
            out.append(tl if t in filipino_words else en)
        else:
            out.append(tl if (tl != t and en == t) else en)
    return out


# ---------------------------------------------------------------- lemmatization
# Dictionary of base forms (lemmas) for words common in the dataset. A lemmatizer returns a real
# dictionary word, while a stemmer only cuts letters off.
LEMMAS = {
    # English
    "won": "win", "winning": "win", "wins": "win", "winner": "winner", "claimed": "claim",
    "claiming": "claim", "verified": "verify", "verifying": "verify", "accounts": "account",
    "expired": "expire", "expires": "expire", "expiring": "expire", "locked": "lock",
    "received": "receive", "receiving": "receive", "was": "be", "is": "be", "are": "be",
    "has": "have", "got": "get", "credited": "credit", "messages": "message", "prizes": "prize",
    "rewards": "reward", "updated": "update", "suspended": "suspend", "suspension": "suspend",
    # Filipino (verb forms -> root)
    "nanalo": "panalo", "manalo": "panalo", "napanalunan": "panalo", "kumita": "kita",
    "kikita": "kita", "magbayad": "bayad", "binayaran": "bayad", "babayaran": "bayad",
    "nakatanggap": "tanggap", "natanggap": "tanggap", "tanggapin": "tanggap",
    "mawawala": "wala", "nawala": "wala", "pindutin": "pindot", "pinindot": "pindot",
    "hihingin": "hingi", "humingi": "hingi", "ibigay": "bigay", "magbigay": "bigay",
    "mag-login": "login", "i-verify": "verify", "i-claim": "claim", "i-update": "update",
    "na-lock": "lock", "ma-lock": "lock", "i-confirm": "confirm",
}


def lemmatize(tokens):
    return [LEMMAS.get(t, t) for t in tokens]


# ---------------------------------------------------------------- normalization
# Common SMS abbreviations and spelling variants mapped to one form
NORMALIZE = {"u": "you", "ur": "your", "pls": "please", "plz": "please", "txt": "text",
             "msg": "message", "acct": "account", "ngaun": "ngayon", "ngyon": "ngayon",
             "nyo": "niyo", "lng": "lang", "pde": "pwede", "pwde": "pwede", "puede": "pwede",
             "d2": "dito", "wag": "huwag", "kc": "kasi", "gcash": "gcash", "g-cash": "gcash",
             "paymaya": "maya", "hrs": "hours", "hr": "hour", "mins": "minutes"}
SPACE = re.compile(r"\s+")


def normalize_spaces(t):
    return SPACE.sub(" ", t).strip()


def normalize_tokens(tokens):
    return [NORMALIZE.get(t, t) for t in tokens]


def tokenize_keep_hyphens(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


# ---------------------------------------------------------------- full pipeline
def pipeline(msg):
    """Every intermediate stage for one message, as a dict."""
    steps = {"original": msg}
    steps["descrambled"] = descramble(msg)
    steps["cleaned (app)"] = normalize_spaces(clean(msg))
    steps["tokens (app / TF-IDF)"] = tokenize(clean(msg))
    hy = normalize_tokens(tokenize_keep_hyphens(clean(msg)))
    steps["normalized tokens"] = hy
    steps["no stop words"] = remove_stopwords(hy)
    steps["stemmed"] = stem(steps["no stop words"])
    steps["lemmatized"] = lemmatize(steps["no stop words"])
    return steps


EXAMPLES = [
    "Nanalo ka ng P5,000! I-claim mo na ngayon bago mag-expire: bit.ly/gcash-prize",
    "BPI SECURITY ALERT: Suspicious login detected. Verify your account within 24hrs: fdsv04.site",
    "Kumita ng P500 araw-araw! Mag-register na sa Sl0ts Casino, libreng bonus: buobet.xyz",
    "Your GCash acct will be LOCKED. Pls i-verify ngaun sa gcash-verify.top",
    "GCash: Para sa iyong seguridad, huwag ibigay ang MPIN o OTP kahit kanino.",
    "Landbank: Hindi namin kailanman hihingin ang iyong OTP o password. Mag-ingat sa mga scam.",
    "Your OTP for online transaction is 258913. Valid for 5 mins. Do not share this with anyone.",
    "Hi po, pwede po ba ako mag-pick up ng parcel mamaya? Salamat!",
    "You have won a brand new iPhone 15! Pindutin ang link para i-claim: bit.ly/winiphone-ph",
    "Na-lock ang iyong Maya account dahil sa hindi awtorisadong login. Mag-login dito: maya-help.online",
    "BDO: PHP 1,000.00 was credited to your account ending 4417 on 10/10.",
    "Congrats VIP! You've won 300% First Deposit Bonus! Claim now: pnlkawin.de",
]


def main():
    for i, msg in enumerate(EXAMPLES, 1):
        print(f"=== Example {i} " + "=" * 50)
        for k, v in pipeline(msg).items():
            print(f"{k:24}: {' | '.join(v) if isinstance(v, list) else v}")
        print()
    print("Links found in example 1:", urls(EXAMPLES[0]))
    print("\nStemming vs lemmatization on single words:")
    for w in ["nanalo", "kumita", "binayaran", "mawawala", "pindutin", "hihingin", "i-verify",
              "mag-login", "won", "verified", "suspended", "messages", "expiring", "accounts"]:
        print(f"  {w:12} stem_en={stem_en(w):10} stem_tl={stem_tl(w):10} lemma={LEMMAS.get(w, w)}")


if __name__ == "__main__":
    main()
