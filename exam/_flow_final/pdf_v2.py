#!/usr/bin/env python3
"""flow_final_v2.html → PDF (A4, <details> 전부 펼침, 라이트 테마). pdf.py 의 인쇄 CSS 재사용.
  python3 -I pdf_v2.py [--out PATH] [--zoom 0.88]
상대경로(../assets) 때문에 인쇄용 임시 html 은 exam/ 안에 만들고 끝나면 지움."""
import argparse, pathlib, re, subprocess, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pdf import PRINT_CSS, CHROME
FLOW = pathlib.Path(__file__).resolve().parent
SRC = FLOW.parent / 'flow_final_v2.html'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(FLOW.parent / 'flow_final_v2.pdf'))
    ap.add_argument('--zoom', default='0.82')  # v1 PDF 글자 크기(8.6pt)에 맞춤
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    t = SRC.read_text(encoding='utf-8')
    t = t.replace('<html lang="ko">', '<html lang="ko" data-theme="light">', 1)
    t = re.sub(r'<details(?![^>]*\bopen\b)', '<details open', t)
    t = t.replace(' loading="lazy"', '')
    t = t.replace('</head>', PRINT_CSS % {'zoom': a.zoom} + '</head>', 1)
    page = SRC.parent / '_print_v2.html'
    page.write_text(t, encoding='utf-8')
    try:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([CHROME, '--headless=new', '--no-sandbox', '--disable-gpu',
                            '--no-pdf-header-footer', '--generate-pdf-document-outline',
                            '--run-all-compositor-stages-before-draw', '--virtual-time-budget=15000',
                            f'--user-data-dir={td}/prof', f'--print-to-pdf={out}', page.as_uri()],
                           capture_output=True, text=True, timeout=300)
    finally:
        page.unlink(missing_ok=True)
    if not out.exists():
        sys.exit('chrome print 실패')
    print(out, f'{out.stat().st_size/1024/1024:.1f} MB')

if __name__ == '__main__':
    main()
