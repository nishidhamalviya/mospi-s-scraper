"""Generate the small sample PDF used by tests (text + one ruled table)."""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def make(path: Path) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    data = [
        ["Month", "CPI Combined", "Inflation (%)"],
        ["September 2025", "197.1", "1.54"],
        ["October 2025", "197.9", "0.25"],
        ["November 2025", "198.0", "0.71"],
    ]
    table = Table(data)
    table.setStyle(
        TableStyle(
            [("GRID", (0, 0), (-1, -1), 0.8, colors.black), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]
        )
    )
    story = [
        Paragraph("Press Release: All India Consumer Price Index for November 2025", styles["Title"]),
        Paragraph(
            "The National Statistics Office released the provisional All India Consumer Price "
            "Index for November 2025. Year-on-year inflation based on the all India CPI "
            "(combined) was 0.71 percent, driven by lower food prices. Rural inflation was "
            "0.10 percent and urban inflation was 1.40 percent.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("Table 1: CPI and year-on-year inflation, all India combined", styles["Heading3"]),
        table,
    ]
    doc.build(story)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "scraper/tests/fixtures/sample.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    make(out)
    print("wrote", out)
