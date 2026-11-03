"""Flatten a private JSON export; descriptive pilot summaries, no automatic exclusions.
Usage: python analyze.py /private/export.json /private/analysis-directory
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
QUALITY={'fg_iaa_pairwise','fg_iaa_solo','hps_v3_base','laion_aesthetic','m3_quality_base'}
CORRESPONDENCE={'clip_base','m3_correspondence_base','hps_v3_base'}

def write(path,rows):
    if not rows:return
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    data=json.loads(Path(sys.argv[1]).read_text());out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    version=json.loads((HERE/'sample_manifest.json').read_text())['sample_version']
    if any(a['sample_version']!=version for a in data['attempts']):
        raise ValueError('Export contains another sample version. Analyze each frozen release with its own metric table.')
    with (HERE/'pair_metrics.csv').open() as f:metric_rows=list(csv.DictReader(f))
    metrics=defaultdict(list)
    for r in metric_rows:metrics[r['pair_id']].append(r)
    rows=[];agreements=[];summaries=defaultdict(list);pairs=defaultdict(list)
    for attempt in data['attempts']:
        state=json.loads(attempt['state']);assignments=json.loads(attempt['assignments'])
        attention=next((a for a in assignments if a['criterion']=='attention'),None)
        attention_answer=state['answers'].get(attention['id'],{}).get('choice') if attention else None
        for index,a in enumerate(assignments):
            answer=state['answers'].get(a['id'],{});choice=answer.get('choice');kind=a['criterion']
            win=int(choice==a.get('target_side')) if choice and kind in ['quality','correspondence'] else None
            correct=int(choice==a['target_side']) if choice and kind=='real_photo' else None
            row={'participant_id':attempt['participant'],'attempt_id':attempt['id'],'attempt_number':attempt['number'],'phase':attempt['phase'],'study_version':attempt['version'],'sample_version':attempt['sample_version'],'manifest_hash':attempt['manifest_hash'],'created_at':attempt['created'],'last_received_at':attempt['updated'],'completed_at':state['completedAt'],'complete':bool(state['completedAt']),'language':state['language'],'trial_number':index+1,'trial_id':a['id'],'pair_id':a['pair_id'],'criterion':kind,'generator':a.get('generator',''),'modifier':a.get('modifier',''),'scene_id':a['scene'],'seed':a.get('seed',''),'experiment':a.get('experiment',''),'target_side':a.get('target_side',''),'answer':choice,'modified_win':win,'real_correct':correct,'generated_chosen_as_real':1-correct if correct is not None else None,'attention_pass':choice==a['expected'] if choice and kind=='attention' else None,'attempt_attention_pass':attention_answer==attention.get('expected') if attention_answer else None,'prompt_shown':kind=='correspondence','duration_ms':state['durations'].get(a['id'],0),'image_error':state['imageErrors'].get(a['id'],False),'answered_at_client':answer.get('updatedAt'),'feedback':state['feedback']}
            rows.append(row)
            if win is not None or correct is not None:
                value=win if win is not None else correct
                key=(attempt['phase'],kind,a['generator'],a['modifier'])
                summaries[key].append(value);pairs[(*key,a['pair_id'])].append(value)
            if win is not None:
                for m in metrics[a['pair_id']]:
                    if m['metric'] not in (QUALITY if kind=='quality' else CORRESPONDENCE) or m['status']!='ok':continue
                    delta=float(m['delta']);prediction=int(delta>0) if delta!=0 else None
                    agreements.append({**{k:row[k] for k in ['participant_id','attempt_id','attempt_number','phase','study_version','pair_id','criterion','generator','modifier']},'metric':m['metric'],'delta':delta,'human_modified_win':win,'metric_predicts_modified':prediction,'agreement':int(win==prediction) if prediction is not None else None})
    write(out/'responses.csv',rows);write(out/'metric_agreement.csv',agreements)
    write(out/'descriptive_summary.csv',[{'phase':k[0],'criterion':k[1],'generator':k[2],'modifier':k[3],'answered_judgments':len(v),'modified_win_rate_or_real_accuracy':sum(v)/len(v),'equal_pair_weight_rate':sum(sum(pv)/len(pv) for pk,pv in pairs.items() if pk[:4]==k)/sum(1 for pk in pairs if pk[:4]==k),'generated_chosen_as_real_rate':1-sum(v)/len(v) if k[1]=='real_photo' else None} for k,v in sorted(summaries.items())])
    write(out/'pair_preferences.csv',[{'phase':k[0],'criterion':k[1],'generator':k[2],'modifier':k[3],'pair_id':k[4],'n':len(v),'human_rate':sum(v)/len(v)} for k,v in sorted(pairs.items())])
    print('Wrote descriptive tables. Repeated judgments are NOT independent; use participant and pair IDs for inference.')

if __name__=='__main__':main()
