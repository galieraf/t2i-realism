"""Render the static aggregate report to a vector PDF, without a browser."""
from pathlib import Path
import sys

from bs4 import BeautifulSoup
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

TEXT = '#172c3b'
MUTED = '#566b77'
TEAL = '#176a73'
MEASURE = TextToPath()


def render(source):
    soup = BeautifulSoup(source.read_text(), 'html.parser')
    output = source.with_suffix('.pdf')
    pages = soup.select('section.page')
    with PdfPages(output, metadata={'Title': soup.title.get_text(), 'Author': 'Rafael Galiev',
                                    'Subject': 'Descriptive image perception pilot; aggregate results'}) as pdf:
        for number, section in enumerate(pages, 1):
            scale = 1.0
            while True:
                fig = plt.figure(figsize=(210/25.4, 297/25.4), facecolor='white')
                y = 14.0
                def box(x, top, width, height, color):
                    fig.patches.append(Rectangle((x/210, 1-(top+height)/297), width/210, height/297,
                                                 transform=fig.transFigure, facecolor=color, edgecolor='none', zorder=0))
                def wrap(text, width, size, bold=False):
                    prop = FontProperties(family='DejaVu Sans', size=size*scale, weight='bold' if bold else 'normal')
                    out = []
                    for paragraph in text.split('\n'):
                        words = paragraph.split()
                        line = ''
                        for word in words:
                            candidate = (line+' '+word).strip()
                            measured = MEASURE.get_text_width_height_descent(candidate, prop, ismath=False)[0]
                            if line and measured > width*72/25.4:
                                out.append(line); line = word
                            else:
                                line = candidate
                        out.append(line)
                    return out
                def text(x, top, lines, size=9, color=TEXT, bold=False):
                    height = size*1.38*25.4/72*scale
                    for i,line in enumerate(lines):
                        fig.text(x/210, 1-(top+i*height)/297, line, fontsize=size*scale,
                                 va='top', color=color, family='DejaVu Sans', weight='bold' if bold else 'normal')
                    return height*len(lines)
                for tag in section.find_all(recursive=False):
                    if tag.name == 'header':
                        box(13,y,184,1.5,TEAL);y+=6*scale
                        y+=text(13,y,[tag.select_one('.eyebrow').get_text()],7.5,TEAL,True)+3*scale
                        y+=text(13,y,wrap(tag.h1.get_text(),184,20,True),20,bold=True)+3*scale
                        y+=text(13,y,wrap(tag.p.get_text(),184,9),9,MUTED)+5*scale
                    elif 'cards' in tag.get('class',[]):
                        for i,card in enumerate(tag.select('.card')):
                            x=13+i*47;box(x,y,43,23*scale,'#eaf4f4')
                            text(x+3,y+3*scale,[card.strong.get_text()],18,TEAL,True)
                            text(x+3,y+12*scale,wrap(card.span.get_text(),37,7.5),7.5,MUTED)
                        y+=28*scale
                    elif tag.name == 'h2':
                        y+=3*scale
                        y+=text(13,y,wrap(tag.get_text(),184,11.5,True),11.5,TEAL,True)+3*scale
                    elif tag.name == 'table':
                        table_rows=tag.find_all('tr');n=len(table_rows[0].find_all(['th','td']))
                        headers=[x.get_text(' ',strip=True) for x in table_rows[0].find_all(['th','td'])]
                        metric_matrix=any(x in ' '.join(headers) for x in ['FG-IAA','CLIP Base']) or ('Overall' in headers and any('FLUX' in h for h in headers))
                        ratios=([.62,.38] if n==2 else [.46,.27,.27] if n==3 else
                                [.23,.39,.19,.19] if n==4 and not metric_matrix else
                                [.28]+[(.72/(n-1))]*(n-1) if metric_matrix else [.27,.24,.27,.11,.11])
                        if len(ratios)!=n:ratios=[1/n]*n
                        widths=[184*r for r in ratios]
                        for row_index,row in enumerate(table_rows):
                            entries=row.find_all(['th','td']);is_header=row_index==0
                            size=7.8 if is_header else 8.4
                            lines=[wrap(entry.get_text('\n',strip=True),width-4,size,is_header) for entry,width in zip(entries,widths)]
                            lineheight=size*1.38*25.4/72*scale
                            height=max(len(v) for v in lines)*lineheight+4*scale
                            box(13,y,184,height,'#e9f0f3' if is_header else '#f5f8fa' if row_index%2==0 else '#ffffff')
                            x=13
                            for values,width in zip(lines,widths):
                                text(x+2,y+2*scale,values,size,MUTED if is_header else TEXT,is_header)
                                x+=width
                            box(13,y+height-.2,184,.2,'#dce5e8');y+=height
                        y+=3*scale
                    elif tag.name == 'p':
                        note='note' in tag.get('class',[])
                        size=8 if note else 8.5
                        lines=wrap(tag.get_text(' ',strip=True),180 if note else 184,size)
                        height=text(17 if note else 13,y,lines,size,MUTED if note else TEXT)
                        if note:box(13,y,0.8,height,'#b8d5da')
                        y+=height+4*scale
                    elif tag.name == 'ul':
                        for li in tag.find_all('li',recursive=False):
                            text(14,y,['•'],9,TEAL)
                            y+=text(19,y,wrap(li.get_text(' ',strip=True),178,9),9)+3*scale
                        y+=2*scale
                if y <= 277:
                    break
                plt.close(fig)
                scale*=0.95
                if scale<.65:
                    raise RuntimeError('Page {} is too dense'.format(number))
            box(13,281,184,.3,'#cad8de')
            text(13,284,['Image Perception Study · pilot-2026-11-v3'],7.5,MUTED)
            text(184,284,['{} / {}'.format(number,len(pages))],7.5,MUTED)
            pdf.savefig(fig)
            if source.stem.endswith(('_cs', '_en')):
                language = source.stem.rsplit('_', 1)[-1]
                fig.savefig(source.with_name('report_{}_page_{}.png'.format(language, number)),dpi=100)
            plt.close(fig)
            print('{} page {}: scale {:.2f}, bottom {:.1f} mm'.format(output.name,number,scale,y))
    return output


if __name__ == '__main__':
    print(render(Path(sys.argv[1])))
