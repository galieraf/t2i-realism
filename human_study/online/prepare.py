"""Freeze score-independent pilot stimuli. Run using the project's Python/Pillow env."""
import csv
import hashlib
import io
import json
import random
import PIL
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = HERE / 'build'
SEED = 20261103
VERSION = 'pilot-2026-11-v3'
EXPERIMENT = 'prompt_v3'
ATTENTION_SCENE = '0'
CELLS = [('FLUX.2_klein_9B', 'detail_quality'), ('FLUX.2_klein_9B', 'photographic_imperfections'),
         ('SD3.5', 'human_anatomy'), ('SD3.5', 'photographic_style'),
         ('SD1.4', 'lighting'), ('SD1.4', 'filename_cue')]

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    BUILD.mkdir(exist_ok=True)
    assets = BUILD / 'public' / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    sources = {}
    exclusions = []
    # Explicit visual review is keyed by source sample ID and independent of scores.
    review = json.loads((HERE / 'photo_review.json').read_text()) if (HERE / 'photo_review.json').exists() else {}
    def asset(path, expected=None):
        source_hash = digest(path)
        if expected and source_hash != expected:
            raise ValueError('Source checksum mismatch: ' + str(path))
        with Image.open(path) as im:
            im.load()
            # Same rule for BOTH classes: EXIF orientation, central square crop,
            # LANCZOS 512x512, RGB, new pixel buffer, no inherited metadata.
            im = ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'), (512,512), method=Image.Resampling.LANCZOS, centering=(.5,.5))
            clean = Image.frombytes('RGB', im.size, im.tobytes())
            out = io.BytesIO()
            clean.save(out, format='PNG', compress_level=6)
        content = out.getvalue()
        sha = hashlib.sha256(content).hexdigest()
        name = sha + '.png'
        target=assets/name
        if not target.exists() or digest(target)!=sha:
            target.write_bytes(content)
        sources[name] = {'source': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), 'source_sha256': source_hash, 'sha256': sha, 'bytes':len(content), 'width':512, 'height':512}
        return {'src':'assets/' + name,'width':512,'height':512}
    pool = []
    used = {ATTENTION_SCENE}  # keep the instruction/demo scene out of outcome trials
    for ci,(gen,mod) in enumerate(CELLS):
        directory = ROOT / 'data/generated' / (gen + '_' + EXPERIMENT)
        data = rows(directory / 'metadata.csv')
        index = {(r['base_prompt_id'],r['seed'],r['modifier_name']):r for r in data}
        scenes = sorted({r['base_prompt_id'] for r in data}, key=int)
        rng.shuffle(scenes)
        chosen = 0
        for scene in scenes:
            if scene in used: continue
            seeds = sorted({r['seed'] for r in data if r['base_prompt_id']==scene and r['modifier_name']==mod and (scene,r['seed'],'none') in index},key=int)
            if not seeds: continue
            seed = rng.choice(seeds)
            base, modified = index[scene,seed,'none'], index[scene,seed,mod]
            assert base['base_prompt'] == modified['base_prompt']
            try:
                a,b = asset(directory/base['image_path']),asset(directory/modified['image_path'])
            except (OSError, ValueError) as e:
                exclusions.append({'experiment':EXPERIMENT,'scene':scene,'generator':gen,'reason':str(e)}); continue
            pool.append({'id':f'p{ci:02d}-{chosen:02d}', 'kind':'preference','cell':f'p{ci}', 'generator':gen,'modifier':mod,'scene':EXPERIMENT+':'+scene,'scene_id':scene,'seed':seed,'experiment':EXPERIMENT,'prompt':base['base_prompt'],'baseline':a,'modified':b})
            used.add(scene); chosen+=1
            if chosen==20: break
        assert chosen==20
    exp = ROOT/'data/laion_face_keep1k_blip_base_v1'
    photos = {r['base_prompt_id']:r for r in rows(exp/'metadata.csv')}
    captions = {str(r['base_prompt_id']):r for r in map(json.loads,(exp/'captioning/captions.jsonl').read_text().splitlines())}
    selection=json.loads((exp/'selection.json').read_text())
    photo_root=Path(selection['source_dataset'])
    # This independent frozen pool must not change when preference sampling consumes
    # a different number of random draws. Revalidate every original BLIP link.
    fixed=json.loads((HERE/'identification_pool.json').read_text())
    generation_indices={}
    for gen in ['FLUX.2_klein_9B','SD3.5','SD1.4']:
        directory=ROOT/'data/generated/laion_face_keep1k_blip_base_v1/512'/gen
        generation_indices[gen]={(r['base_prompt_id'],r['seed'],r['modifier_name']):r for r in rows(directory/'metadata.csv')}
    pending=[]
    exclusions.extend(fixed['exclusions'])
    for pair in fixed['pool']:
        photo=photos[pair['scene_id']];cap=captions[pair['scene_id']]
        r=generation_indices[pair['generator']][pair['scene_id'],pair['seed'],pair['modifier']]
        assert photo['caption_source']==pair['caption_source']=='blip'
        assert photo['caption']==r['base_prompt']==cap['blip_caption']==pair['prompt']
        assert photo['sha256']==cap['image_sha256']
        assert photo['sample_id']==cap['sample_id']==pair['sample_id']
        directory=ROOT/'data/generated/laion_face_keep1k_blip_base_v1/512'/pair['generator']
        for role,path,expected in [('real',photo_root/photo['image_path'],photo['sha256']),
                                   ('generated',directory/r['image_path'],None)]:
            source=fixed['sources'][pair[role]['src'].split('/')[-1]]
            assert str(path)==str(ROOT/source['source'])
            prepared=asset(path,expected or source['source_sha256'])
            assert prepared==pair[role] and sources[prepared['src'].split('/')[-1]]==source
        pending.append(pair);pool.append(pair)
    assert len(pending)==60 and len({p['scene'] for p in pending})==60
    directory=ROOT/'data/generated'/('FLUX.2_klein_9B_'+EXPERIMENT)
    check_rows=[r for r in rows(directory/'metadata.csv') if r['base_prompt_id']==ATTENTION_SCENE and r['seed']=='1000']
    baseline=next(r for r in check_rows if r['modifier_name']=='none')
    modified=next(r for r in check_rows if r['modifier_name']=='detail_quality')
    check={'id':'attention','kind':'attention','scene':EXPERIMENT+':'+ATTENTION_SCENE,'scene_id':ATTENTION_SCENE,'seed':'1000','expected':'B',
           'A':asset(directory/baseline['image_path']), 'B':asset(directory/modified['image_path'])}
    manifest={'study_version':VERSION,'sample_version':VERSION,'phase':'pilot','random_seed':SEED,'preparation':'exif-orient, center-square crop, RGB, LANCZOS 512, fresh buffer PNG compress_level=6; identical for both classes','pool':pool,'attention':check,'sources':sources,'exclusions':exclusions,'review_complete':all(review.get(r['sample_id'],{}).get('decision')=='keep' and review[r['sample_id']].get('reviewed_generated_sha256')==r['generated']['src'].split('/')[-1][:-4] for r in pending), 'pillow_version':PIL.__version__}
    manifest['preference_selection']={'experiment':EXPERIMENT,'scene_scope':'all scenes in each generator metadata.csv; no 0-199 restriction','reserved_attention_scene':ATTENTION_SCENE,'sampling':'score-independent shuffled unique scenes, one random matched seed per scene'}
    manifest['identification_selection']={'source_sample_version':fixed['source_sample_version'],'frozen_pool':'identification_pool.json','sha256':digest(HERE/'identification_pool.json')}
    provenance_paths = [ROOT/'data/generated'/(g+'_'+EXPERIMENT)/'metadata.csv' for g in dict(CELLS)] + [exp/'metadata.csv',exp/'selection.json',exp/'captioning/captions.jsonl'] + [ROOT/'data/generated/laion_face_keep1k_blip_base_v1/512'/g/'metadata.csv' for g in ['FLUX.2_klein_9B','SD3.5','SD1.4']]
    provenance_paths += [ROOT/'data/prompts/prompts_v3.json', ROOT/'data/prompts/prompt_splits_v3.json']
    manifest['metadata_sources'] = [{'source':str(p.relative_to(ROOT)), 'sha256':digest(p)} for p in provenance_paths]
    frozen = HERE/'sample_manifest.json'
    if frozen.exists():
        previous=json.loads(frozen.read_text())
        if previous['sample_version']==VERSION and previous!=manifest:
            raise ValueError('Frozen sample changed. Investigate inputs/preparation and bump VERSION before replacing a release.')
    (BUILD/'manifest.private.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    # Tracked provenance, never served by the backend.
    (HERE/'sample_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    for start in range(0,len(pending),20):
        sheet=Image.new('RGB',(1200,5*155),'white'); draw=ImageDraw.Draw(sheet)
        for n,r in enumerate(pending[start:start+20]):
            x=(n%4)*300; y=(n//4)*155
            for side,key in enumerate(['real','generated']):
                im=Image.open(BUILD/'public'/r[key]['src']); im.thumbnail((140,125));sheet.paste(im,(x+side*145,y+25))
            draw.text((x,y+3),f"{r['sample_id']} / {r['id']}", fill='black')
        sheet.save(BUILD/f'review-{start//20}.jpg')
    print(f"{len(pool)} pairs, {len(sources)} assets, review_complete={manifest['review_complete']}")

if __name__=='__main__': main()
