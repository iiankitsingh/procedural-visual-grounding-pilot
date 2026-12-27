"""Read-only check of the original experiment, including its historical README.

The live README is an evolving index. Its original checksum still describes
README.md at the immutable initial commit, never the current documentation.
All other original manifest entries must match the current checkout exactly.
"""
from pathlib import Path
import hashlib
import subprocess

ROOT=Path(__file__).resolve().parent
ORIGINAL_COMMIT='ad00315c30374b00cf8252d1f24bff7e251e626f'
ORIGINAL_MANIFEST_SHA='b72da3bbc3323cd43c0224329a12138c50a77e5771b6420659b1f5609f4af623'
ORIGINAL_ENTRIES=1697


def digest(data):return hashlib.sha256(data).hexdigest()


def git_blob(root,path):
    try:
        return subprocess.check_output(['git','show',f'{ORIGINAL_COMMIT}:{path}'],cwd=root,stderr=subprocess.PIPE)
    except (OSError,subprocess.CalledProcessError) as exc:
        raise ValueError(f'Original Git object is required. Fetch exactly: git fetch --depth=1 origin {ORIGINAL_COMMIT}') from exc


def verify_entries(root,manifest,original_readme,expected_count):
    seen=set();current_count=0;historical_count=0
    for line in manifest.decode('utf-8').splitlines():
        expected,relative=line.split('  ',1)
        if relative in seen:raise ValueError(f'Duplicate original entry: {relative}')
        seen.add(relative)
        if relative=='./README.md':
            if digest(original_readme)!=expected:raise ValueError('Original README digest differs')
            if not (root/'README.md').is_file():raise ValueError('Living README is missing')
            historical_count+=1
        else:
            path=root/relative
            if not path.is_file() or digest(path.read_bytes())!=expected:raise ValueError(f'Original artifact missing or changed: {relative}')
            current_count+=1
    if len(seen)!=expected_count or historical_count!=1:raise ValueError('Incomplete original manifest')
    return current_count,historical_count


def verify(root=ROOT):
    original_manifest=git_blob(root,'SHA256SUMS')
    if digest(original_manifest)!=ORIGINAL_MANIFEST_SHA:raise ValueError('Pinned historical manifest digest differs')
    current_manifest=(root/'SHA256SUMS').read_bytes()
    if current_manifest!=original_manifest:raise ValueError('Historical checksum manifest changed')
    current,historical=verify_entries(root,original_manifest,git_blob(root,'README.md'),ORIGINAL_ENTRIES)
    print(f'PASS: {current} current original artifacts and {historical} historical README Git blob verified against unchanged original manifest.')
    print('Living README is intentionally not compared to the original README digest; no other original checksum is skipped.')

if __name__=='__main__':verify()
