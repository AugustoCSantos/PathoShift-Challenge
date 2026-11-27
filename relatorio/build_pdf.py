"""Gera o PDF de entrega a partir do relatório escrito no Claude Doc do grupo.

O texto é escrito e revisado no documento compartilhado (aba "Relatório"). Para
gerar o PDF, exporte essa aba em Word (.docx, menu Exportar do documento) e rode:

    pip install -r relatorio/requirements.txt
    python relatorio/build_pdf.py relatorio/relatorio.docx

O script converte o .docx em HTML (mammoth), troca o layout de documento pelo de
relatório acadêmico (A4, duas colunas, Times 9,5 pt, figuras com legenda) e gera
relatorio/relatorio.pdf com o WeasyPrint. Ao final, informa quantas páginas o
corpo ocupa: o enunciado limita a 6 páginas, sem contar referências e apêndice.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import mammoth
from weasyprint import CSS, HTML
from weasyprint.text.fonts import FontConfiguration

HERE = Path(__file__).resolve().parent
# Times New Roman, se existir (Windows/WSL); senão, as serifadas livres comuns no Linux
FONT_DIRS = [Path("/mnt/c/Windows/Fonts"), Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/msttcorefonts")]
FONT_FILES = {("normal", "normal"): "times.ttf", ("bold", "normal"): "timesbd.ttf",
              ("normal", "italic"): "timesi.ttf", ("bold", "italic"): "timesbi.ttf"}


def font_css() -> str:
    for d in FONT_DIRS:
        if (d / "times.ttf").exists():
            return "\n".join(
                f"@font-face {{ font-family: 'Relatorio Serif'; font-weight: {w}; font-style: {s}; "
                f"src: url('{(d / f).as_uri()}'); }}" for (w, s), f in FONT_FILES.items() if (d / f).exists())
    return ""


def reshape(html: str) -> str:
    """Do HTML do documento para a estrutura do relatório."""
    # Linha de identificação do documento (data · menção), que não pertence ao relatório
    html = re.sub(r"(</h1>)<p>[^<]*@[^<]*</p>", r"\1", html, count=1)
    # Autores logo abaixo do título
    html = re.sub(r"(</h1>)<p>", r'\1<p class="authors">', html, count=1)
    # Resumo: título + primeiro parágrafo numa caixa que ocupa a largura toda
    html = re.sub(r"<h2>Resumo</h2>(<p>.*?</p>)", r'<div class="abstract"><h2>Resumo</h2>\1</div>', html,
                  count=1, flags=re.S)
    # Figura = parágrafo com a imagem + parágrafo de legenda logo depois
    html = re.sub(r'<p>(<img [^>]*/>)</p><p>(?:<em>)?(Figura \d+\..*?)(?:</em>)?</p>',
                  r'<figure>\1<figcaption>\2</figcaption></figure>', html, flags=re.S)
    html = re.sub(r'<figcaption>(Figura \d+\.)', r'<figcaption><strong>\1</strong>', html)
    # Figuras largas (mosaicos de imagens: Figuras 1 e 5) ocupam as duas colunas
    html = re.sub(r'<figure>(<img [^>]*/><figcaption><strong>Figura (?:1|5)\.)', r'<figure class="wide">\1', html)
    # Tabelas com 5 colunas ou mais ocupam as duas colunas da página
    def widen(m):
        header = re.search(r"<tr>(.*?)</tr>", m.group(0), flags=re.S)
        n = len(re.findall(r"<t[hd][ >]", header.group(1))) if header else 0
        # O WeasyPrint só faz column-span em blocos: a tabela vai dentro de um div
        return f'<div class="wide-table">{m.group(0)}</div>' if n >= 5 else m.group(0)
    html = re.sub(r"<table>.*?</table>", widen, html, flags=re.S)
    # A frase que apresenta a tabela ("...:") vai junto com ela, para não ficar sozinha numa coluna
    html = re.sub(r'(<p>[^<]{0,200}:</p>)<div class="wide-table">', r'<div class="wide-table">\1', html)
    # Blocos de código: o .docx os marca com uma âncora "bongo_lang_*" e quebras de linha
    html = re.sub(r'<p><a id="bongo_lang_[^"]*"></a>(.*?)</p>',
                  lambda m: "<pre>" + re.sub(r"<br\s*/?>", "\n", m.group(1)) + "</pre>", html, flags=re.S)
    # Pós-texto (não conta no limite de páginas): referências e apêndice
    html = html.replace("<h2>Referências</h2>", '<div class="post"><h2>Referências</h2>', 1)
    if '<div class="post">' in html:
        html += "</div>"
    return html


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera relatorio.pdf a partir do .docx exportado do Claude Doc")
    ap.add_argument("docx", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "relatorio.pdf")
    args = ap.parse_args()

    body = reshape(mammoth.convert_to_html(args.docx.open("rb")).value)
    page = f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Relatório</title></head><body>{body}</body></html>'
    css = font_css() + (HERE / "estilo.css").read_text(encoding="utf-8")
    fonts = FontConfiguration()  # sem isso o @font-face é ignorado
    doc = HTML(string=page, base_url=str(HERE)).render(
        stylesheets=[CSS(string=css, font_config=fonts)], font_config=fonts)
    doc.write_pdf(args.out)

    # Página em que começam as Referências: é onde o corpo termina
    refs = next((i + 1 for i, p in enumerate(doc.pages)
                 if any("Referências" in (box.text or "") for box in _texts(p._page_box))), None)
    if refs is None:
        print(f"{args.out}: {len(doc.pages)} páginas (seção Referências não encontrada)")
    else:
        status = "dentro do limite de 6" if refs <= 6 else "ACIMA do limite de 6"
        print(f"{args.out}: {len(doc.pages)} páginas; o corpo termina na página {refs}, onde começam "
              f"as Referências ({status})")
    sys.exit(0)


def _texts(box):
    """Percorre as caixas de texto de uma página do WeasyPrint."""
    if hasattr(box, "text"):
        yield box
    for child in getattr(box, "children", []) or []:
        yield from _texts(child)


if __name__ == "__main__":
    main()
