"""Check all-scenes prompt_v3 sampling and unchanged BLIP identification."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

class Sample(unittest.TestCase):
    def test_frozen_v3_pool(self):
        manifest = json.loads((HERE/'sample_manifest.json').read_text())
        self.assertEqual(manifest,json.loads((HERE/'build/manifest.private.json').read_text()))
        self.assertEqual(manifest['sample_version'],'pilot-2026-11-v3')
        preference = [p for p in manifest['pool'] if p['kind']=='preference']
        self.assertEqual(len(preference),120)
        self.assertEqual(len({p['scene_id'] for p in preference}),120)
        self.assertEqual(sorted(Counter(p['cell'] for p in preference).values()),[20]*6)
        for p in preference:
            self.assertEqual(p['experiment'],'prompt_v3')
            self.assertTrue(p['scene'].startswith('prompt_v3:'))
            for role in ['baseline','modified']:
                source=manifest['sources'][p[role]['src'].split('/')[-1]]['source']
                self.assertEqual(Path(source).parts[:3],('data','generated',p['generator']+'_prompt_v3'))
        for gen in {p['generator'] for p in preference}:
            self.assertTrue(any(int(p['scene_id'])>199 for p in preference if p['generator']==gen))
        attention=manifest['attention']
        self.assertTrue(attention['scene'].startswith('prompt_v3:'))
        self.assertNotIn(attention['scene'],{p['scene'] for p in preference})
        for role in ['A','B']:
            source=manifest['sources'][attention[role]['src'].split('/')[-1]]['source']
            self.assertIn('FLUX.2_klein_9B_prompt_v3',Path(source).parts)
        previous=json.loads((HERE/'samples/pilot-2026-11-v2/sample_manifest.json').read_text())
        real=[p for p in manifest['pool'] if p['kind']=='real_photo']
        self.assertEqual(real,[p for p in previous['pool'] if p['kind']=='real_photo'])
        self.assertEqual(real,json.loads((HERE/'identification_pool.json').read_text())['pool'])
        self.assertEqual(len(real),60)
        self.assertTrue(manifest['review_complete'])
        for p in real:
            for role in ['real','generated']:
                name=p[role]['src'].split('/')[-1]
                self.assertEqual(manifest['sources'][name],previous['sources'][name])
        self.assertEqual(len(manifest['sources']),362)
        for filename,record in manifest['sources'].items():
            path=HERE/'build/public/assets'/filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),record['sha256'])
            with Image.open(path) as im:
                self.assertEqual(im.size,(512,512));self.assertEqual(im.mode,'RGB')
                self.assertEqual(im.format,'PNG');self.assertFalse(im.info)

    def test_metrics_do_not_reuse_v2(self):
        sources=json.loads((HERE/'metric_sources.json').read_text())
        for source in sources:
            self.assertEqual(source['experiment'],'prompt_v3')
            self.assertEqual(source['sample_version'],'pilot-2026-11-v3')
            self.assertTrue(source['source'].startswith('outputs/image_scores_prompt_v3/'))
            if source['status']=='not_available':self.assertIsNone(source['sha256'])
        with (HERE/'pair_metrics.csv').open() as f: rows=list(csv.DictReader(f))
        preference=[r for r in rows if r['metric']!='m3_authenticity']
        self.assertEqual(len(preference),840)
        self.assertEqual(set(Counter(r['pair_id'] for r in preference).values()),{7})
        for row in rows:
            if row['status']!='ok':self.assertEqual(row['delta'],'')
            else:self.assertAlmostEqual(float(row['modified'])-float(row['baseline']),float(row['delta']),places=6)

if __name__=='__main__':unittest.main(verbosity=2)
