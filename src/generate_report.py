"""Compile docs/report.md -> docs/report.pdf (the project's single report).

The v1 version of this script hard-coded the leaky v1 results; it was replaced by a renderer that reads the markdown,
so the PDF cannot drift from the text.   Run: python -m src.generate_report
"""
import pathlib

from src.render_md_pdf import render

BASE = pathlib.Path(__file__).parent.parent

if __name__ == "__main__":
    render(BASE / "docs" / "report.md", BASE / "docs" / "report.pdf")
