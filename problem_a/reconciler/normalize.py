"""Turn raw register rows into cleaned, comparable records.

Each record is split into parts that carry different evidence:
  stem      first distinctive word of the name     ("ravika")
  industry  last distinctive word                  ("minerals") - decoys differ here
  core      all distinctive words, joined          ("ravika brothers minerals")
  legal     canonical legal form                   ("pte")
plus city (3-letter key), address, possible dates, registry digits, jurisdiction.
"""
import re

from rapidfuzz.fuzz import ratio as _ratio

_TOKEN = re.compile(r"[a-z0-9]+")
_MONTHS = {m: i + 1 for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}
_ISO = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})$")
_SLASH = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})$")
_TEXT = re.compile(r"(\d{1,2}) ([A-Za-z]{3})[a-z]* (\d{4})$")
_YEAR = re.compile(r"(\d{4})$")

# Abbreviations seen in true pairs of the sample key.
ABBREV = {
    "intl": "international", "bros": "brothers", "brother": "brothers",
    "pharma": "pharmaceuticals", "infra": "infrastructure",
    "tech": "technologies", "technology": "technologies",
    "inds": "industries", "ind": "industries", "ent": "enterprises",
    "engg": "engineering", "eng": "engineering", "elec": "electronics",
    "chem": "chemicals", "import": "imports", "export": "exports",
    "natl": "national", "grp": "group", "intnl": "international",
}

# Legal-form words -> canonical family. Removed from the distinctive name.
LEGAL = {
    "ltd": "ltd", "limited": "ltd", "llc": "llc", "inc": "inc",
    "incorporated": "inc", "corp": "corp", "corporation": "corp",
    "plc": "plc", "gmbh": "gmbh", "ag": "ag", "aktiengesellschaft": "ag",
    "sa": "sa", "sarl": "sarl", "bv": "bv", "nv": "nv", "pte": "pte",
    "pvt": "pvt", "private": "pvt", "ltda": "ltda", "kk": "kk",
    "kabushiki": "kk", "kaisha": "kk", "fze": "fze", "pet": "pte", "tda": "ltda",
    # glued pairs seen when a space is lost ("Pte.Ltd." -> "pteltd")
    "pteltd": "pte", "pvtltd": "pvt", "coltd": "ltd", "colltd": "ltd",
}
# Connector noise that both registers add or drop freely.
NOISE = {"and", "co", "the", "company"}
# Long legal words that typos can split or glue ("Kabushik Kaisha", "I ncorporated").
_LONG_LEGAL = ["limited", "incorporated", "corporation", "kabushiki", "kaisha",
               "aktiengesellschaft", "private"]


def _fuzzy_legal(w):
    if len(w) < 5:
        return ""
    for lw in _LONG_LEGAL:
        if abs(len(w) - len(lw)) <= 2 and _ratio(w, lw) >= 85:
            return LEGAL[lw]
    return ""


def _clean_name(raw):
    s = raw.lower().replace(".", "").replace("&", " and ").replace("o/s", " overseas ")
    words = [ABBREV.get(w, w) for w in _TOKEN.findall(s)]
    core, legal = [], []
    n = len(words)
    for k, w in enumerate(words):
        if w in LEGAL:
            legal.append(LEGAL[w])
        elif w in NOISE or len(w) == 1:
            continue
        elif k >= n - 2 and k > 0 and _fuzzy_legal(w):
            legal.append(_fuzzy_legal(w))
        else:
            core.append(w)
    return core, legal


def _valid(y, m, d):
    import calendar
    return 1800 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= calendar.monthrange(y, m)[1]


def parse_dates(raw):
    """Calendar-checked wrapper: impossible dates ('31/02/1990', '0000-00-00') are junk
    values shared by unrelated rows, so they count as missing."""
    dates, year, amb = _parse_dates(raw)
    dates = frozenset(d for d in dates if _valid(*d))
    if not (1800 <= year <= 2100):
        return frozenset(), 0, False
    if not dates and raw.strip() and not _YEAR.match(raw.strip()):
        return frozenset(), 0, False
    return dates, year, amb and len(dates) > 1


def _parse_dates(raw):
    """Return (set of possible (y, m, d) dates, year or 0, ambiguous flag)."""
    s = raw.strip()
    if not s:
        return frozenset(), 0, False
    m = _ISO.match(s)
    if m:
        return frozenset({(int(m[1]), int(m[2]), int(m[3]))}), int(m[1]), False
    m = _SLASH.match(s)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        out = set()
        if b <= 12 and a <= 31:
            out.add((y, b, a))      # DD/MM/YYYY
        if a <= 12 and b <= 31:
            out.add((y, a, b))      # MM/DD/YYYY
        return frozenset(out), y, len(out) > 1
    m = _TEXT.match(s)
    if m and m[2].lower() in _MONTHS:
        return frozenset({(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))}), int(m[3]), False
    m = _YEAR.match(s)
    if m:
        return frozenset(), int(m[1]), False
    return frozenset(), 0, False


def _looks_like_address(s):
    return "," in s or any(ch.isdigit() for ch in s)


class Record:
    __slots__ = ("rid", "core", "core_str", "stem", "industry", "middle", "legal",
                 "jur", "city", "address", "addr_num", "dates", "year",
                 "date_ambiguous", "reg")

    def __init__(self, row):
        self.rid = row["record_id"]
        core, legal = _clean_name(row.get("name", ""))
        self.core = core
        self.core_str = " ".join(core)
        self.stem = core[0] if core else ""
        self.industry = core[-1] if len(core) > 1 else ""
        self.middle = frozenset(core[1:-1])
        self.legal = legal[-1] if legal else ""
        self.jur = row.get("jurisdiction", "").strip().upper()

        city = row.get("city", "").strip()
        addr = row.get("address_line", "").strip()
        if _looks_like_address(city) and not _looks_like_address(addr):
            city, addr = addr, city          # the two columns were swapped
        if not city and addr and "," in addr:
            city = addr.rsplit(",", 1)[1].strip()   # "7 Commerce House, Dallas"
        self.city = city.lower()[:3]          # "DAL" == "Dallas"
        self.address = " ".join(_TOKEN.findall(addr.lower()))
        num = re.match(r"\s*(\d+)", addr)
        self.addr_num = num.group(1) if num else ""

        self.dates, self.year, self.date_ambiguous = parse_dates(row.get("incorporated", ""))
        ref = row.get("registry_ref", "").strip()
        digits = "".join(ch for ch in ref if ch.isdigit())
        self.reg = digits if len(digits) >= 5 else ""


def load(path):
    import csv
    with open(path, encoding="utf-8", newline="") as f:
        return [Record(r) for r in csv.DictReader(f)]
