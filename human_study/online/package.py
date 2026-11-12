"""Create a portable private deployment bundle; never publish the archive as a website."""
import hashlib
import json
from pathlib import Path
import tarfile
from prepare import HERE,ROOT

def main():
    m=json.loads((HERE/'sample_manifest.json').read_text())
    assert m['review_complete']
    assert json.loads((HERE/'build/manifest.private.json').read_text())==m
    files=list((HERE/'samples').rglob('*.json'))+list((HERE/'samples').rglob('*.csv'))+list(HERE.glob('*.py'))+list((HERE/'deploy').glob('*'))
    files += [HERE/n for n in ['requirements-runtime.txt','sample_manifest.json','photo_review.json','identification_pool.json','pair_metrics.csv','metric_sources.json','README.md','DEPLOYMENT.md','VERIFICATION.md','build/manifest.private.json']]
    files += [ROOT/'human_study/prototype/dist'/n for n in ['index.html','styles.css','app.js','transport.js','study-core.js','favicon.svg']]
    for name,r in m['sources'].items():
        file=HERE/'build/public/assets'/name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256']
        files.append(file)
    target=HERE/'build'/('image-study-'+m['study_version']+'.tar.gz')
    with tarfile.open(target,'w:gz') as archive:
        for file in sorted(files):archive.add(file,arcname=str(file.relative_to(ROOT)),recursive=False)
    sha=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(target.suffix+'.sha256').write_text(sha+'  '+target.name+'\n')
    print(str(target),f'{target.stat().st_size/1024**2:.1f} MiB',sha)

if __name__=='__main__':main()
