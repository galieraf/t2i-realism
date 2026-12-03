"""Build a CMP website bundle, with all research files denied by .htaccess."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

from prepare import HERE


def main():
    manifest = json.loads((HERE / 'sample_manifest.json').read_text())
    release = HERE / 'build' / ('image-study-' + manifest['study_version'] + '.tar.gz')
    digest = hashlib.sha256(release.read_bytes()).hexdigest()
    if digest != release.with_suffix('.gz.sha256').read_text().split()[0]:
        raise ValueError('Release checksum mismatch')
    target = release.with_name('image-study-cgi-' + manifest['study_version'] + '.tar.gz')
    with tarfile.open(target, 'w:gz') as out:
        def add(name, content, mode=0o644):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = mode
            out.addfile(info, io.BytesIO(content))
        # Write the deny rule before any private file is extracted.
        add('private/.htaccess', b'Require all denied\n')
        add('private/protection-test.txt', b'THIS FILE MUST RETURN HTTP 403\n')
        with tarfile.open(release) as source:
            for member in source.getmembers():
                relative = Path(member.name)
                if member.isreg() and not relative.is_absolute() and '..' not in relative.parts:
                    add('private/app/' + member.name, source.extractfile(member).read())
                else:
                    raise ValueError('Unexpected release member: ' + member.name)
        directory = tarfile.TarInfo('private/data')
        directory.type = tarfile.DIRTYPE
        # setgid: researcher group can read snapshots; sticky: other local users
        # cannot remove files owned by the web process. CGI can create its files.
        directory.mode = 0o3777  # CGI also needs directory read permission for fsync.
        out.addfile(directory)
        add('index.cgi', (HERE / 'deploy/index.cgi').read_bytes(), mode=0o755)
        add('index.html', b'<!doctype html><meta charset="utf-8"><title>Image Perception Study</title>'
            b'<script>location.replace("index.cgi/" + location.search + location.hash)</script>'
            b'<a href="index.cgi/">Open the survey / Otevrit dotaznik</a>')
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.gz.sha256').write_text(sha + '  ' + target.name + '\n')
    print(target, f'{target.stat().st_size / 1024**2:.1f} MiB', sha)


if __name__ == '__main__':
    main()
