"""Check the restricted preference sample and preservation of BLIP identification."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest
from PIL import Image

HERE = Path(__file__).resolve().parent

class Sample(unittest.TestCase):
    def test_restricted_frozen_pool(self):
        manifest = json.loads((HERE/'sample_manifest.json').read_text())
        self.assertEqual(manifest, json.loads((HERE/'build/manifest.private.json').read_text()))
        self.assertEqual(manifest['sample_version'], 'pilot-2026-11-v2')
        preference = [p for p in manifest['pool'] if p['kind']=='preference']
        self.assertEqual(len(preference),120)
        self.assertEqual(len({p['scene_id'] for p in preference}),120)
        self.assertEqual(sorted(Counter(p['cell'] for p in preference).values()),[20]*6)
        for p in preference:
            self.assertLessEqual(0,int(p['scene_id']))
            self.assertLessEqual(int(p['scene_id']),199)
            self.assertEqual(p['experiment'],'prompt_v2')
        attention = manifest['attention']
        self.assertLessEqual(0,int(attention['scene_id']))
        self.assertLessEqual(int(attention['scene_id']),199)
        self.assertNotIn(attention['scene'],{p['scene'] for p in preference})
        previous=json.loads((HERE/'samples/pilot-2026-11-v1/sample_manifest.json').read_text())
        real=[p for p in manifest['pool'] if p['kind']=='real_photo']
        self.assertEqual(real,[p for p in previous['pool'] if p['kind']=='real_photo'])
        self.assertEqual(len(real),60)
        self.assertTrue(manifest['review_complete'])
        for p in real:
            for role in ['real','generated']:
                key=p[role]['src'].split('/')[-1]
                self.assertEqual(manifest['sources'][key],previous['sources'][key])
        self.assertEqual(len(manifest['sources']),362)
        for filename,record in manifest['sources'].items():
            path=HERE/'build/public/assets'/filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),record['sha256'])
            with Image.open(path) as im:
                self.assertEqual(im.size,(512,512));self.assertEqual(im.mode,'RGB')
                self.assertEqual(im.format,'PNG');self.assertFalse(im.info)

if __name__=='__main__':unittest.main(verbosity=2)
