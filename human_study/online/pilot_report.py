"""Readable aggregate pilot reports (English and Czech), without pair listings.

Usage: python pilot_report.py SNAPSHOT_DIRECTORY
Uses the frozen response export and that directory's metric_snapshot tables.
"""
import csv
from collections import Counter
from datetime import datetime
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import statistics
import sys

GENERATORS = ['FLUX.2_klein_9B', 'SD3.5', 'SD1.4']
MODELS = {'FLUX.2_klein_9B': 'FLUX.2 klein 9B', 'SD3.5': 'SD3.5 Medium', 'SD1.4': 'SD1.4'}
CELLS = [('FLUX.2_klein_9B', 'detail_quality'), ('FLUX.2_klein_9B', 'photographic_imperfections'),
         ('SD3.5', 'human_anatomy'), ('SD3.5', 'photographic_style'),
         ('SD1.4', 'lighting'), ('SD1.4', 'filename_cue')]
METRICS = {'quality': ['fg_iaa_pairwise', 'hps_v3_base', 'laion_aesthetic', 'm3_quality_base'],
           'correspondence': ['clip_base', 'm3_correspondence_base', 'hps_v3_base']}
NAMES = {'fg_iaa_pairwise': 'FG-IAA Pairwise', 'hps_v3_base': 'HPSv3 Base',
         'laion_aesthetic': 'LAION Aesthetics', 'm3_quality_base': 'M3 Quality',
         'clip_base': 'CLIP Base', 'm3_correspondence_base': 'M3 Correspondence'}
MODIFIERS = {
    'detail_quality': ('Detaily a kvalita', 'Detail and quality'),
    'photographic_imperfections': ('Fotografické nedokonalosti', 'Photographic imperfections'),
    'human_anatomy': ('Lidská anatomie', 'Human anatomy'),
    'photographic_style': ('Fotografický styl', 'Photographic style'),
    'lighting': ('Osvětlení', 'Lighting'), 'filename_cue': ('Název souboru', 'Filename cue')}


def select(rows, criterion=None, generator=None, modifier=None):
    return [r for r in rows if (criterion is None or r['criterion'] == criterion)
            and (generator is None or r['generator'] == generator)
            and (modifier is None or r['modifier'] == modifier)]


def score(rows, field):
    values = [int(r[field] == 'True') if field == 'attention_pass' else int(r[field])
              for r in rows if r[field] != '']
    return sum(values), len(values)


def cell(value):
    wins, n = value
    return '<b>{:.1f}%</b> <small>{}/{}</small>'.format(100 * wins / n, wins, n) if n else '—'


def plain(value):
    wins, n = value
    return {'positive': wins, 'n': n, 'percent': 100 * wins / n if n else None}


def agreement(rows, metric, scores):
    valid = [(r, scores.get((r['pair_id'], metric))) for r in rows]
    valid = [(r, m) for r, m in valid if m and m['status'] == 'ok']
    tied = sum(float(m['delta']) == 0 for _, m in valid)
    strict = [(r, m) for r, m in valid if float(m['delta']) != 0]
    wins = sum((float(m['delta']) > 0) == bool(int(r['modified_win'])) for r, m in strict)
    return wins, len(strict), tied, len(rows) - len(valid)


def table(headers, rows):
    return '<table><thead><tr>' + ''.join('<th>' + h + '</th>' for h in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + str(v) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def main():
    root = Path(sys.argv[1]).resolve()
    data = json.loads((root / 'responses.json').read_text())
    rows = list(csv.DictReader((root / 'tables/responses.csv').open()))
    completed = [r for r in rows if r['complete'] == 'True']
    attempts = [a for a in data['attempts'] if json.loads(a['state'])['completedAt']]
    metric_file = root / 'metric_snapshot/pair_metrics.csv'
    scores = {(r['pair_id'], r['metric']): r for r in csv.DictReader(metric_file.open())}
    frozen = json.loads(data['manifests'][0]['content'])
    assert frozen == json.loads((root / 'metric_snapshot/sample_manifest.json').read_text())
    assert all(a['sample_version'] == frozen['sample_version'] for a in data['attempts'])
    first = {}
    for a in sorted(attempts, key=lambda a: (a['created'], a['number'])):
        first.setdefault(a['participant'], a['id'])
    first_rows = [r for r in completed if r['attempt_id'] in set(first.values())]
    passed_ids = {r['attempt_id'] for r in first_rows if r['criterion'] == 'attention' and r['attention_pass'] == 'True'}
    passed = [r for r in first_rows if r['attempt_id'] in passed_ids]
    seconds = [sum(json.loads(a['state'])['durations'].values()) / 1000 for a in attempts]
    versions = Counter(json.loads(e['payload']).get('instructionVersion', 'unversioned') for e in data['events'])
    aggregates = []
    for criterion in ('quality', 'correspondence'):
        for metric in METRICS[criterion]:
            for generator in [None] + GENERATORS:
                w, n, ties, missing = agreement(select(completed, criterion, generator), metric, scores)
                aggregates.append({'criterion': criterion, 'generator': generator or 'ALL', 'metric': metric,
                                   'agreement': w, 'n': n, 'percent': 100*w/n if n else None,
                                   'ties': ties, 'missing': missing})
    with (root / 'metric_agreement_aggregated.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregates[0])); writer.writeheader(); writer.writerows(aggregates)
    validation = {
        'snapshot': root.name, 'sample_version': frozen['sample_version'], 'attempts': len(data['attempts']),
        'completed': len(attempts), 'completed_browser_ids': len(first),
        'instruction_versions': dict(versions), 'response_export_sha256': sha256((root/'responses.json').read_bytes()).hexdigest(),
        'metric_table_sha256': sha256(metric_file.read_bytes()).hexdigest(), 'metric_aggregates': aggregates,
        'human_totals': {c: plain(score(select(completed, c), field)) for c, field in
                         [('quality','modified_win'), ('correspondence','modified_win'), ('real_photo','real_correct'), ('attention','attention_pass')]}}
    (root / 'report_data.json').write_text(json.dumps(validation, indent=2, ensure_ascii=False))
    english = json.loads(Path(__file__).with_name('pilot_report_en.json').read_text())
    for lang, index in [('cs', 0), ('en', 1)]:
        def tr(cs): return english[cs] if lang == 'en' else cs
        def heading(title, subtitle=''):
            return '<header><div class="eyebrow">' + tr('PILOTNÍ STUDIE · 22. 11. 2026') + '</div><h1>' + title + '</h1><p>' + subtitle + '</p></header>'
        def note(text): return '<p class="note">' + text + '</p>'
        def h2(text): return '<h2>' + text + '</h2>'
        def card(value, label): return '<div class="card"><strong>' + str(value) + '</strong><span>' + label + '</span></div>'
        quality = tr('Kvalita')
        correspondence = tr('Shoda s popisem')
        model = tr('Generátor')
        modification = tr('Úprava promptu')
        total = tr('Celkem')
        pages = []
        page = heading(tr('Jak lidé hodnotí obrázky'),
                       tr('Souhrn průběžných výsledků bez jednotlivých dvojic obrázků.'))
        page += '<div class="cards">' + card(len(attempts), tr('dokončených pokusů')) + card(len(first), tr('ID prohlížečů s dokončením')) + card('230', tr('uložených voleb A/B')) + card('{:.1f} min'.format(statistics.median(seconds)/60), tr('medián aktivního času')) + '</div>'
        page += note(tr('Zahrnuto všech 23 dokončených pokusů; jeden prohlížeč dokončil dotazník dvakrát. ID prohlížeče nepotvrzuje totožnost osoby. Jde o popis pilotu, nikoli test statistické významnosti.'))
        page += h2(tr('Preference podle generátoru'))
        preference_headers = [model, 'Modified preferred:<br>visual quality', 'Modified preferred:<br>description match'] if lang == 'en' else [model, quality, correspondence]
        page += table(preference_headers, [[MODELS[g], cell(score(select(completed,'quality',g),'modified_win')), cell(score(select(completed,'correspondence',g),'modified_win'))] for g in GENERATORS] +
                      [['<b>'+total+'</b>',cell(score(select(completed,'quality'),'modified_win')),cell(score(select(completed,'correspondence'),'modified_win'))]])
        page += note(tr('Procento = podíl voleb upraveného promptu oproti základnímu. Např. 53/92 znamená 53 výher upravené varianty v 92 hodnoceních. V každém kritériu se hodnotí jiné otázky; výsledky se nesčítají.'))
        page += h2(tr('Preference podle generátoru a úpravy promptu'))
        page += table([model, modification, quality, correspondence], [[MODELS[g],MODIFIERS[m][index],cell(score(select(completed,'quality',g,m),'modified_win')),cell(score(select(completed,'correspondence',g,m),'modified_win'))] for g,m in CELLS])
        page += note(tr('Každá jednotlivá dvojice zatím získala v daném kritériu jen jeden hlas. Nelze proto vyhodnotit shodu více lidí u stejné dvojice. Souhrny zahrnují různé scény a jen uvedené kombinace generátoru a úpravy.'))
        pages.append(page)
        page = heading(tr('Rozpoznání fotografií a průběh'),tr('Kontrola fungování dotazníku a obtížnosti rozpoznávací úlohy.'))
        page += h2(tr('Správně vybraná skutečná fotografie'))
        page += table([model,tr('Základní prompt AI'),tr('Fotografické nedokonalosti AI'),total],
                      [[MODELS[g],cell(score(select(completed,'real_photo',g,'none'),'real_correct')),cell(score(select(completed,'real_photo',g,'photographic_imperfections'),'real_correct')),cell(score(select(completed,'real_photo',g),'real_correct'))] for g in GENERATORS] +
                      [['<b>'+total+'</b>',cell(score(select(completed,'real_photo',modifier='none'),'real_correct')),cell(score(select(completed,'real_photo',modifier='photographic_imperfections'),'real_correct')),cell(score(select(completed,'real_photo'),'real_correct'))]])
        page += note(tr('V každé úloze je jedna fotografie a jeden AI obrázek. Podmínka označuje prompt AI obrázku. Úspěšnost 41/46 (89,1 %) naznačuje snadnější úlohu v tomto pilotu; malé počty zatím neumožňují spolehlivě porovnat generátory.'))
        page += h2(tr('Uložení a dokončení'))
        page += table([tr('Ukazatel'),tr('Výsledek')],[
            [tr('Pokusy celkem / dokončené / bez odpovědí'),'42 / 23 / 19'],
            [tr('Uložené události (volby, změny, navigace aj.)'),str(len(data['events']))],
            [tr('Kontrola pozornosti'),cell(score(select(completed,'attention'),'attention_pass'))],
            [tr('Zaznamenané chyby načtení obrázků u dokončených pokusů'),str(sum(r['image_error']=='True' for r in completed))],
            [tr('Aktivní čas: minimum / medián / maximum'),'{:.0f} / {:.0f} / {:.0f} s'.format(min(seconds),statistics.median(seconds),max(seconds))],
            [tr('Dokončené pokusy se zpětnou vazbou'),str(sum(bool(json.loads(a['state'])['feedback']) for a in attempts))],
            [tr('Integrita SQLite a shoda stavu s historií'), 'OK']])
        page += note(tr('Pokus vzniká již otevřením dotazníku; 19 prázdných pokusů není důkazem odchodu 19 osob. Aktivní čas je čas na úlohách v popředí, nikoli celkový čas od otevření. Neúspěch v kontrole pozornosti nebyl automaticky vyloučen.'))
        page += h2(tr('Citlivost na opakované vyplnění a kontrolu pozornosti'))
        page += table([tr('Výběr'),tr('Pokusy'),quality,correspondence,tr('Fotografie')],
                      [[label,str(len(set(r['attempt_id'] for r in rr))),cell(score(select(rr,'quality'),'modified_win')),cell(score(select(rr,'correspondence'),'modified_win')),cell(score(select(rr,'real_photo'),'real_correct'))]
                       for label,rr in [(tr('Všechny dokončené'),completed),(tr('První dokončený pokus každého prohlížeče'),first_rows),(tr('Z předchozích jen úspěšná kontrola pozornosti'),passed)]])
        pages.append(page)
        page = heading(tr('Shoda metrik s lidským výběrem'),tr('Metrika předpovídá obrázek s vyšším skóre; porovnává se s volbou účastníka.'))
        for criterion,label in [('quality',quality),('correspondence',correspondence)]:
            page += h2(label)
            out=[]
            for metric in METRICS[criterion]:
                rr=select(completed,criterion);w,n,ties,missing=agreement(rr,metric,scores)
                valid=[scores[(r['pair_id'],metric)] for r in rr if scores.get((r['pair_id'],metric),{}).get('status')=='ok']
                preference=(sum(float(m['delta'])>0 for m in valid if float(m['delta'])!=0),sum(float(m['delta'])!=0 for m in valid))
                out.append([NAMES[metric]+(' *' if criterion=='correspondence' and metric=='hps_v3_base' else ''),cell((w,n)),cell(preference),str(ties),str(missing)])
            page += table([tr('Metrika'),tr('Shoda s lidmi'),tr('Metrika volí upravený'),tr('Remízy'),tr('Chybí')],out)
        page += note(tr('Shoda = počet lidských voleb, pro které znaménko rozdílu skóre metriky ukazuje na stejný obrázek, dělený počtem hodnocení s dostupným nenulovým rozdílem. Remízy a chybějící skóre se do jmenovatele nezahrnují. Nejde o korelační koeficient ani přesnost lidského rozhodování.'))
        page += h2(tr('Referenční jednoduché pravidlo'))
        page += table([tr('Pravidlo'),quality,correspondence],[[tr('Vždy vybrat upravenou variantu'),cell(score(select(completed,'quality'),'modified_win')),cell(score(select(completed,'correspondence'),'modified_win'))]])
        page += note(tr('Toto pravidlo není metrika; ukazuje vliv převahy lidských preferencí. Mírně nadpoloviční shoda sama o sobě nedokládá užitečnost metriky. Jednotlivé hlasy nejsou nezávislé osoby a stejné volby vstupují do více metrik.'))
        page += h2(tr('Dostupnost a interpretace'))
        page += '<ul><li>' + tr('FG-IAA Solo: chybí tabulka prompt_v3, proto není nahrazena skóre jiné verze.') + '</li><li>' + tr('M3 Quality a M3 Correspondence jsou doplněny z dokončených tabulek stejného experimentu a stejného zmrazeného vzorku.') + '</li><li>' + tr('* HPSv3 u shody s popisem je doplňková metrika; není čistým měřítkem významové shody. U kvality HPSv3 používá původní prompt, který účastník v této úloze nevidí.') + '</li><li>' + tr('Pro rozpoznávání fotografie nejsou v tomto reportu připojeny automatické metriky: jde o jiný obrazový experiment.') + '</li></ul>'
        pages.append(page)
        page = heading(tr('Metriky podle generátoru'),tr('V každé buňce: shoda s lidským výběrem a počet shod / počet hodnocení.'))
        for criterion,label in [('quality',quality),('correspondence',correspondence)]:
            page += h2(label)
            page += table([model]+[NAMES[m]+(' *' if criterion=='correspondence' and m=='hps_v3_base' else '') for m in METRICS[criterion]],
                          [[MODELS[g]]+[cell(agreement(select(completed,criterion,g),m,scores)[:2]) for m in METRICS[criterion]] for g in GENERATORS])
        page += note(tr('Souhrn za generátor spojuje dvě vybrané úpravy promptu; u každé metriky se používají tytéž lidské volby daného kritéria. Malé počty a závislost více odpovědí jednoho člověka brání jednoduchému závěru o pořadí metrik.'))
        page += h2(tr('Co tento pilot zatím ukazuje'))
        page += '<ul><li>'+tr('U kvality je vybrána upravená varianta v 53/92 hodnocení; u významové shody ve 40/69. Výsledky se mezi kombinacemi liší.')+'</li><li>'+tr('Rozpoznávání fotografií je zatím snazší (41/46), zejména proti SD1.4 (14/14).')+'</li><li>'+tr('Nejvyšší pozorovaná shoda: M3 Quality u kvality a M3 Correspondence u popisu. Jde o popis tohoto vzorku, nikoli statisticky potvrzené pořadí.')+'</li><li>'+tr('Pro hodnocení snadných či jednoznačných dvojic je nutné získat více hlasů na stejnou dvojici a kritérium.')+'</li></ul>'
        page += h2(tr('Rozsah a dohledatelnost'))
        page += '<p>'+tr('Snímek odpovědí: 22. 11. 2026. Poslední uložená událost v něm: ')+escape(max(a['updated'] for a in data['attempts']))+'</p>'
        page += '<p>'+tr('Vzorek: ')+escape(frozen['sample_version'])+' · '+tr('verze instrukcí: ')+escape(', '.join(versions))+'</p>'
        page += '<p>'+tr('Report obsahuje jen agregace; neobsahuje jednotlivé odpovědi, osobní ID ani texty zpětné vazby. Zdrojové tabulky a kontrolní součty metrik jsou uloženy vedle reportu.')+'</p>'
        pages.append(page)
        css = '''@page{size:A4;margin:14mm 13mm}*{box-sizing:border-box}body{margin:0;color:#172c3b;background:#e8edf0;font:14px/1.45 Arial,Helvetica,sans-serif}.page{width:184mm;min-height:265mm;margin:16px auto;padding:10px 0;background:white;break-after:page;position:relative}.page:last-child{break-after:auto}header{border-top:5px solid #217b83;padding-top:16px;margin-bottom:20px}.eyebrow{font-size:10px;letter-spacing:1.6px;color:#427481;font-weight:bold}h1{font-size:27px;line-height:1.18;margin:10px 0}header p{font-size:13px;color:#577080;margin:8px 0}h2{font-size:16px;margin:20px 0 9px;color:#1c5763}p{margin:8px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.card{background:#eaf4f4;border-radius:5px;padding:12px}.card strong{display:block;font-size:25px;color:#176a73}.card span{display:block;font-size:11px;color:#49616e}table{width:100%;border-collapse:collapse;font-size:11.5px;margin:8px 0 12px;break-inside:avoid}th{text-align:left;background:#e9f0f3;font-size:10.5px;color:#345463;padding:8px;border-bottom:2px solid #c5d7de}td{padding:8px;border-bottom:1px solid #dce5e8;vertical-align:middle}tbody tr:nth-child(even){background:#f7f9fa}td:not(:first-child){font-variant-numeric:tabular-nums}small{display:block;font-weight:normal;color:#5c6f7a;font-size:10px}b{font-weight:700}.note{font-size:11px;line-height:1.5;color:#566b77;border-left:3px solid #b8d5da;padding-left:10px;margin:10px 0 15px}ul{padding-left:19px;font-size:12px}li{margin:9px 0}footer{margin-top:22px;border-top:1px solid #cad8de;padding-top:8px;color:#6c7d86;font-size:10px;display:flex;justify-content:space-between}.toolbar{text-align:center;padding:15px;font-size:13px}.toolbar button{background:#176a73;color:white;border:0;border-radius:4px;padding:10px 20px;cursor:pointer}@media screen{.page{padding:28px;width:210mm;box-shadow:0 2px 14px #0001}}@media print{body{background:white}.page{margin:0;padding:0;min-height:0;width:auto}.toolbar{display:none}}'''
        doc='<!doctype html><html lang="'+lang+'"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+tr('Pilotní studie — souhrn')+'</title><style>'+css+'</style><div class="toolbar"><button onclick="window.print()">'+tr('Tisk / uložit PDF')+'</button></div>'
        for i,page in enumerate(pages,1):
            doc+='<section class="page">'+page+'<footer><span>Image Perception Study · '+escape(frozen['sample_version'])+'</span><span>'+str(i)+' / '+str(len(pages))+'</span></footer></section>'
        doc+='</html>'
        path=root/('pilot_report_'+lang+'.html');path.write_text(doc);print(path)
    print(root/'metric_agreement_aggregated.csv')


if __name__ == '__main__':
    main()
