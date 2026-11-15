"""Join frozen prompt_v3 stimuli to scores from that exact experiment only.
Missing/in-progress v3 tables are explicit; never substitute prompt_v2 scores.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from prepare import ROOT, HERE

SCORES = ROOT/'outputs/image_scores_prompt_v3'
METRICS = [
    ('fg_iaa_solo', 'fg_iaa/per_image_scores.csv', 'fg_iaa_score'),
    ('hps_v3_base', 'hps_v3/base_prompt/per_image_scores.csv', 'hps_base_prompt'),
    ('laion_aesthetic', 'laion_aesthetic_v1/per_image_scores.csv', 'aesthetic_score'),
    ('m3_quality_base', 'm3_agiqa/base_prompt/quality/{generator}/per_image_scores.csv', 'm3_quality_base_prompt'),
    ('clip_base', 'clip_correspondence/base_prompt/per_image_scores.csv', 'clip_sim_base'),
    ('m3_correspondence_base', 'm3_agiqa/base_prompt/correspondence/{generator}/per_image_scores.csv', 'm3_correspondence_base_prompt'),
]

def main():
    manifest = json.loads((HERE/'sample_manifest.json').read_text())
    pairs = [p for p in manifest['pool'] if p['kind']=='preference']
    if any(p['experiment']!='prompt_v3' for p in pairs):
        raise ValueError('This score mapping is for prompt_v3 only; use the archived release for earlier samples.')
    output, provenance = [], []
    def load(path, metric):
        record = {'metric':metric,'source':str(path.relative_to(ROOT)),
                  'experiment':'prompt_v3','sample_version':manifest['sample_version']}
        if not path.is_file():
            provenance.append({**record,'status':'not_available','sha256':None})
            return []
        # Hash exactly the table snapshot being parsed, even if a producer later
        # replaces its report. Do not read or modify evaluators' live caches.
        content = path.read_bytes()
        provenance.append({**record,'status':'available','sha256':hashlib.sha256(content).hexdigest()})
        return csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    def source_path(pair, role):
        name = pair[role]['src'].split('/')[-1]
        return Path(manifest['sources'][name]['source'])
    def finite(value):
        try: return value is not None and math.isfinite(float(value))
        except (ValueError,TypeError): return False
    for metric, relative, column in METRICS:
        paths = sorted({SCORES/relative.format(generator=p['generator']+'_'+p['experiment']) for p in pairs})
        wanted = {(p['generator']+'_'+p['experiment'],'images/'+source_path(p,role).name,p['seed'])
                  for p in pairs for role in ['baseline','modified']}
        index = {}
        for path in paths:
            for row in load(path, metric):
                key = (row.get('generator'),row.get('image_path'),row.get('seed'))
                if key in wanted:
                    if key in index: raise ValueError(f'Duplicate metric identity: {metric} {key}')
                    index[key] = row
        for p in pairs:
            values = []
            for role in ['baseline','modified']:
                row = index.get((p['generator']+'_'+p['experiment'],'images/'+source_path(p,role).name,p['seed']))
                if row:
                    assert row['base_prompt_id']==p['scene_id'] and row['modifier_name']==('none' if role=='baseline' else p['modifier'])
                    if 'base_prompt' in row: assert row['base_prompt']==p['prompt']
                value = row.get(column) if row else None
                values.append(value if finite(value) else None)
            a,b = values
            output.append({'pair_id':p['id'],'metric':metric,'baseline':a,'modified':b,
                           'delta':float(b)-float(a) if a is not None and b is not None else None,
                           'status':'ok' if a is not None and b is not None else 'missing'})
    metric = 'fg_iaa_pairwise'
    wanted = {(p['generator']+'_'+p['experiment'],p['scene_id'],p['seed'],p['modifier']) for p in pairs}
    index = {}
    for r in load(SCORES/'fg_iaa/pairwise/per_pair_scores.csv',metric):
        key = (r.get('generator'),r.get('base_prompt_id'),r.get('seed'),r.get('modifier_name'))
        if key in wanted:
            if key in index: raise ValueError(f'Duplicate pairwise identity: {key}')
            index[key] = r
    for p in pairs:
        r = index.get((p['generator']+'_'+p['experiment'],p['scene_id'],p['seed'],p['modifier']))
        if r:
            for key,role in [('modified_image_path','modified'),('baseline_image_path','baseline')]:
                assert Path(r[key]).name==source_path(p,role).name
        valid = r and all(finite(r.get(k)) for k in ['baseline_score','modified_score','delta'])
        output.append({'pair_id':p['id'],'metric':metric,'baseline':r['baseline_score'] if valid else None,
                       'modified':r['modified_score'] if valid else None,'delta':r['delta'] if valid else None,
                       'status':'ok' if valid else 'missing'})
    # Identification is the unchanged BLIP experiment. Do not attach authenticity
    # scores from prompt_v3 or the original LAION-caption experiment.
    for p in manifest['pool']:
        if p['kind']=='real_photo':
            output.append({'pair_id':p['id'],'metric':'m3_authenticity','baseline':None,'modified':None,
                           'delta':None,'status':'not_calculated_on_these_images'})
    with (HERE/'pair_metrics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(output)
    (HERE/'metric_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    from collections import Counter
    counts = Counter((r['metric'],r['status']) for r in output)
    for key,count in sorted(counts.items()): print(*key,count)

if __name__=='__main__': main()
