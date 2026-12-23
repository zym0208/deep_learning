# Final report (December 2026 rework)

`report_source.txt` is the text; `refs.py` the reference list; `build_report.py` turns them into
`out/report.docx` (the December IEEE Word template, body replaced) and `out/report.pdf` (LibreOffice).

    pip install python-docx
    python report/final/build_report.py

Markup is described at the top of `build_report.py`. Yellow `[PENDING ...]` blocks mark results that
had not arrived at build time. `NUMBERS.md` maps every number to its source file.
