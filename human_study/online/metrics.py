"""Join frozen pairs to existing scores by exact generator, image path and seed.
No score participates in stimulus selection. Missing values are explicit.
"""
import csv
import hashlib
import json
from pathlib import Path
from prepare import ROOT, HERE

METRICS=[
 ('fg_iaa_solo','fg_iaa/per_image_scores.csv','fg_iaa_score'),
 ('hps_v3_base','hps_v3/per_image_scores.csv','hps_base_prompt'),
 ('laion_aesthetic','laion_aesthetic_v1/per_image_scores.csv','aesthetic_score'),
 ('m3_quality_base','m3_agiqa_jobs/base_prompt/quality/per_image_scores.csv','m3_quality_base_prompt'),
 ('clip_base','clip_correspondence/per_image_scores.csv','clip_sim_base'),
 ('m3_correspondence_base','m3_agiqa_jobs/base_prompt/correspondence/per_image_scores.csv','m3_correspondence_base_prompt'),
]

def main():
    manifest=json.loads((HERE/'sample_manifest.json').read_text())
    pairs=[p for p in manifest['pool'] if p['kind']=='preference']
    output=[]; provenance=[]
    for metric,relative,column in METRICS:
        path=ROOT/'outputs/image_scores'/relative
        provenance.append({'metric':metric,'source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        with path.open() as f:
            index={(r['generator'],r['image_path'],r['seed']):r for r in csv.DictReader(f)}
        for p in pairs:
            records=[]
            for role in ['baseline','modified']:
                src=manifest['sources'][p[role]['src'].split('/')[-1]]['source']
                image='images/'+Path(src).name
                record=index.get((p['generator']+'_prompt_v2',image,p['seed']))
                records.append(record.get(column) if record else None)
            a,b=records
            output.append({'pair_id':p['id'],'metric':metric,'baseline':a,'modified':b,'delta':float(b)-float(a) if a is not None and b is not None else None,'status':'ok' if a is not None and b is not None else 'missing'})
    path=ROOT/'outputs/image_scores/fg_iaa/pairwise/per_pair_scores.csv'
    provenance.append({'metric':'fg_iaa_pairwise','source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    with path.open() as f:
        index={(r['generator'],r['base_prompt_id'],r['seed'],r['modifier_name']):r for r in csv.DictReader(f)}
    for p in pairs:
        r=index.get((p['generator']+'_prompt_v2',p['scene_id'],p['seed'],p['modifier']))
        if r:
            for key,role in [('modified_image_path','modified'),('baseline_image_path','baseline')]:
                assert Path(r[key]).name==Path(manifest['sources'][p[role]['src'].split('/')[-1]]['source']).name
        output.append({'pair_id':p['id'],'metric':'fg_iaa_pairwise','baseline':r['baseline_score'] if r else None,'modified':r['modified_score'] if r else None,'delta':r['delta'] if r else None,'status':'ok' if r else 'missing'})
    # The available M3 authenticity outputs cover prompt_v2, not these BLIP files.
    # Never substitute another experiment's scores even when scene numbers match.
    for p in manifest['pool']:
        if p['kind']=='real_photo':output.append({'pair_id':p['id'],'metric':'m3_authenticity','baseline':None,'modified':None,'delta':None,'status':'not_calculated_on_these_images'})
    with (HERE/'pair_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n");writer.writeheader();writer.writerows(output)
    (HERE/'metric_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'{len(output)} metric rows; {sum(r["status"]=="missing" for r in output)} missing preference scores')

if __name__=='__main__':main()
