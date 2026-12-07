#!/usr/bin/env python3
"""flow_final_v2.html → PDF (A4, <details> 전부 펼침, 라이트 테마). pdf.py 의 인쇄 CSS 재사용.
  python3 -I pdf_v2.py [--out PATH] [--zoom 0.72]
상대경로(../assets) 때문에 인쇄용 임시 html 은 exam/ 안에 만들고 끝나면 지움."""
import argparse, pathlib, re, subprocess, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pdf import PRINT_CSS, CHROME
FLOW = pathlib.Path(__file__).resolve().parent
SRC = FLOW.parent / 'flow_final_v2.html'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(FLOW.parent / 'flow_final_v2.pdf'))
    ap.add_argument('--zoom', default='0.72')  # 본문 8.6pt = v1 PDF와 같은 글자 크기. v1은 pdf.py 0.88로 찍었지만
    # 카드 11-3-2의 넓은 영어 줄 때문에 Chrome이 페이지를 자동 축소해서 실제론 ~0.71이었음 (0.82는 본문 9.8pt로 커짐)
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
