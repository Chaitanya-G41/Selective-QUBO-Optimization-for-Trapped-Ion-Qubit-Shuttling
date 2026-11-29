"""Render the corrected Markdown report so PDF and Markdown share one source."""
from pathlib import Path
from html import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def create_pdf(output_path):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('Cell', fontName='Helvetica', fontSize=7, leading=9))
    story = []
    lines = (Path(__file__).parent / 'docs' / 'FINAL_RESEARCH_REPORT.md').read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c.strip() for c in lines[i].strip('|').split('|')]
                if not all(set(c) <= set('-: ') for c in cells):
                    rows.append([Paragraph(escape(c), styles['Cell']) for c in cells])
                i += 1
            table = Table(rows, colWidths=[535 / len(rows[0])] * len(rows[0]), repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#dbe7f2')),
                ('GRID', (0,0), (-1,-1), .3, colors.HexColor('#bdcbd7')),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f4f7fa')]),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('TOPPADDING', (0,0), (-1,-1), 5), ('BOTTOMPADDING', (0,0), (-1,-1), 5)]))
            story.extend([table, Spacer(1, 10)])
            continue
        if line:
            style = 'Title' if line.startswith('# ') else 'Heading2' if line.startswith('## ') else 'BodyText'
            text = line.lstrip('# ') if line.startswith('#') else line
            story.extend([Paragraph(escape(text), styles[style]), Spacer(1, 6)])
        i += 1
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.drawString(36, 20, 'External benchmark results | Modelled movement; CPU routing measurements')
        canvas.drawRightString(570, 20, str(doc.page))
    SimpleDocTemplate(str(output_path), rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36).build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == '__main__':
    create_pdf(Path(__file__).parent / 'docs' / 'FINAL_RESEARCH_REPORT.pdf')
    print('Generated FINAL_RESEARCH_REPORT.pdf from FINAL_RESEARCH_REPORT.md')
