"""Parse journal_v5/FINAL_REPORT_v5.md into tables (read only).

Usage (library):  from fr_v5 import load;  FR = load();  FR["H2-1"].row("SOP-Cap - random gate_wc superior", "(i) 주")
Each table: key (e.g. "1", "2", "3a", "H1-1", "S-2", "E-8c"), title, header (list), rows (list of lists of str).
Cell text is kept as in the report (Unicode minus is normalized to "-").
"""
import hashlib
import re
from pathlib import Path

FR_PATH = Path(__file__).resolve().parents[2] / "journal_v5" / "FINAL_REPORT_v5.md"
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?")


def norm(s):
    return s.replace("−", "-").replace("–", "-").strip()


class Table:
    def __init__(self, key, title):
        self.key, self.title, self.header, self.rows = key, title, [], []

    def col(self, name):
        hits = [i for i, h in enumerate(self.header) if h == name]
        if len(hits) != 1:
            raise KeyError(f"table {self.key}: column {name!r} -> {len(hits)} hits in {self.header}")
        return hits[0]

    def find(self, **match):
        """rows whose cells equal the given values; keys are header names (spaces -> _ not needed: pass a dict)."""
        out = []
        for r in self.rows:
            if all(r[self.col(k)] == v for k, v in match.items()):
                out.append(r)
        return out

    def get(self, match, col):
        rows = self.find(**match)
        if len(rows) != 1:
            raise KeyError(f"table {self.key}: {match} -> {len(rows)} rows")
        return rows[0][self.col(col)]

    def numbers(self):
        vals = []
        for r in self.rows:
            for c in r:
                c = re.sub(r"(\d)-(\d)", r"\1 \2", c.replace("**", ""))   # ranges "0.1934-0.1997" are not negative numbers
                for m in NUM.finditer(c):
                    t = m.group(0).replace(",", "")
                    try:
                        vals.append(float(t))
                    except ValueError:
                        pass
        return vals


def load(path=FR_PATH):
    text = Path(path).read_text()
    tables, cur, title = {}, None, None
    for line in text.split("\n"):
        m = re.match(r"\*\*표 ([^.]+)\.\s*(.*?)\*\*", line)
        if m:
            key = m.group(1).split(" (")[0].strip()
            cur = Table(key, norm(m.group(2)))
            if key in tables:
                raise ValueError(f"duplicate table key {key}")
            tables[key] = cur
            continue
        if cur is not None and line.startswith("|"):
            cells = [norm(c) for c in line.strip().strip("|").split("|")]
            if not cur.header:
                cur.header = cells
            elif set("".join(cells)) <= set("-: "):
                continue
            else:
                cur.rows.append(cells)
        elif cur is not None and cur.rows and not line.startswith("|"):
            cur = None
    return tables


def sha256(path=FR_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    T = load()
    print("FINAL_REPORT_v5 sha256", sha256()[:16], "tables", len(T))
    for k, t in T.items():
        print(f"{k:6s} rows {len(t.rows):3d} cols {len(t.header):2d}  {t.title[:60]}")
