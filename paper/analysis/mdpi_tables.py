"""MDPI layout of the generated tables (2026-12-20, journal_mdpi/; called by write() of make_tables_v4.py and make_tables.py).

The table bodies of the generators are unchanged; this step only changes the float around them:
- table* -> table (the MDPI class has one column);
- the caption block (\\caption ... its %KO lines ... \\label) is moved above the tabular (MDPI: table captions on top);
- every tabular is wrapped in \\fitwidth{...} (main.tex): a table wider than the text column is moved into the left margin
  (full page width); only a table wider than the full width would be scaled, and that is written to the log.
No number is touched.
"""
import re


def mdpi_layout(text):
    text = text.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
    assert text.count("\\begin{table}") == 1 and text.count("\\caption{") == 1 and text.count("\\label{tab:") == 1, text[:200]
    if "\\fitwidth{" not in text:
        assert text.count("\\begin{tabular}") == text.count("\\end{tabular}") >= 1   # two stacked tabulars: each is wrapped
        text = text.replace("\\begin{tabular}", "\\fitwidth{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    lines = text.split("\n")
    b = next(i for i, l in enumerate(lines) if l.startswith("\\begin{table}"))
    c = next(i for i, l in enumerate(lines) if l.startswith("\\caption{"))
    lab = next(i for i, l in enumerate(lines) if l.startswith("\\label{tab:"))
    e = next(i for i, l in enumerate(lines) if l.startswith("\\end{table}"))
    assert b < c < lab == e - 1, (b, c, lab, e)          # the caption block is the end of the float
    cap = lines[c:lab + 1]
    return "\n".join(lines[:b + 1] + cap + lines[b + 1:c] + lines[e:])
