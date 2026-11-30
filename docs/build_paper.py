"""Typeset the Markdown manuscript and archived experiment figures as a review PDF."""
import argparse
from html import escape
from pathlib import Path
import re
from urllib.parse import urlsplit

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


def rich(value):
    text = escape(value)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                  r'<a href="\2" color="#00645e"><u>\1</u></a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\x60([^\x60]+)\x60", r'<font name="PaperSans">\1</font>', text)
    def equation(match):
        expr = match[1]
        for source, symbol in [(r"\mu", "μ"), (r"\lambda", "λ"), (r"\log", " ln "),
                               (r"\times", " × "), ("_1", "<sub>1</sub>"), ("^2", "<super>2</super>")]:
            expr = expr.replace(source, symbol)
        if "\\" in expr:
            raise ValueError(f"Unsupported math notation: {expr}")
        return expr
    return re.sub(r"\$([^$]+)\$", equation, text)


def fonts(directory):
    for family, file in [("PaperSerif","DejaVuSerif"), ("PaperBold","DejaVuSerif-Bold"),
                         ("PaperSans","DejaVuSans"), ("PaperSansBold","DejaVuSans-Bold")]:
        pdfmetrics.registerFont(TTFont(family, str(directory/(file+".ttf"))))
    pdfmetrics.registerFontFamily("PaperSerif",normal="PaperSerif",bold="PaperBold")
    pdfmetrics.registerFontFamily("PaperSans",normal="PaperSans",bold="PaperSansBold")


def typeset(source, output, transfer, design):
    figure_root = {"design_d1": design, "revision_location": source.resolve().parents[1]}
    width = A4[0]
    margin = 48
    available = width - 2*margin - 12
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=margin, rightMargin=margin,
                            topMargin=48,bottomMargin=46,title=source.read_text(encoding="utf-8").splitlines()[0][2:],
                            author="meshb")
    def style(name,face,size,leading,**kwargs):
        return ParagraphStyle(name,fontName=face,fontSize=size,leading=leading,textColor=colors.HexColor("#18282c"),
                              **kwargs)
    body=style("Body","PaperSerif",9.6,14.2,spaceAfter=8,allowWidows=0,allowOrphans=0)
    title=style("Title","PaperSansBold",24,30,spaceAfter=14,keepWithNext=True)
    heading=style("Heading","PaperSansBold",15,19,spaceBefore=9,spaceAfter=6,keepWithNext=True)
    sub=style("Subheading","PaperSansBold",11.3,15,spaceBefore=6,spaceAfter=4,keepWithNext=True)
    cell=style("Table body","PaperSans",7.3,10.2)
    th=style("Table heading","PaperSansBold",7.35,10.2)
    caption=style("Caption","PaperSans",8,11,spaceBefore=3,spaceAfter=10)
    blocks=[]
    fig_no=0
    for chunk in re.split(r"\n\s*\n", source.read_text(encoding="utf-8").strip()):
        if chunk.startswith("#"):
            marker, text=chunk.split(" ",1)
            blocks.append(Paragraph(rich(text),{"#":title,"##":heading,"###":sub}[marker]))
        elif chunk.startswith("|"):
            rows=[[s.strip() for s in line.strip().strip("|").split("|")] for line in chunk.splitlines()]
            del rows[1]
            count=len(rows[0])
            if not all(len(row)==count for row in rows):
                raise ValueError("Ragged manuscript table")
            weights=[1.32]+[1.]*(count-1)
            data=[[Paragraph(rich(s),th if i==0 else cell) for s in row] for i,row in enumerate(rows)]
            tab=Table(data,colWidths=[available*w/sum(weights) for w in weights],repeatRows=1)
            tab.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e7f0ef")),
                ("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#3c6669")),
                ("LINEBELOW",(0,-1),(-1,-1),.55,colors.HexColor("#95aaa9")),
                ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),
                ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
            blocks.append(KeepTogether([tab,Spacer(1,9)]) if len(rows)<=9 else tab)
        elif chunk.startswith("!["):
            match=re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)",chunk)
            if not match:
                raise ValueError("Invalid manuscript figure")
            relative=urlsplit(match[2]).path.split("/runs/",1)[1]
            parent=figure_root.get(relative.split("/", 1)[0], transfer)
            path=parent/"runs"/relative
            with Raster.open(path) as image:
                iw,ih=image.size
            height_limit = 330 if relative.startswith("revision_location/") else 270
            scale=min(available/iw,height_limit/ih)
            fig_no+=1
            blocks.append(KeepTogether([Image(str(path),width=iw*scale,height=ih*scale),
                                        Paragraph(f"<b>Figure {fig_no}.</b> "+rich(match[1]),caption)]))
        else:
            blocks.append(Paragraph(rich(" ".join(chunk.splitlines())),body))
    def footer(canvas, _doc):
        canvas.setStrokeColor(colors.HexColor("#cad8d7"))
        canvas.line(margin,36,width-margin,36)
        canvas.setFont("PaperSans",7.1)
        canvas.setFillColor(colors.HexColor("#425d61"))
        canvas.drawString(margin,23,"Mesh sizing for nonlinear bending  /  Research manuscript")
        canvas.drawRightString(width-margin,23,str(canvas.getPageNumber()))
    doc.build(blocks,onFirstPage=footer,onLaterPages=footer)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer",type=Path,required=True,help="Checkout containing the #7 study")
    parser.add_argument("--design",type=Path,required=True,help="Checkout containing the #20 study")
    parser.add_argument("--fonts",type=Path,help="Directory containing the DejaVu font family")
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("paper_review.pdf"))
    args=parser.parse_args()
    if not args.fonts:
        import matplotlib
        args.fonts=Path(matplotlib.get_data_path())/"fonts/ttf"
    fonts(args.fonts)
    typeset(Path(__file__).with_name("paper_draft.md"),args.out,args.transfer,args.design)
