"""Restore a checksum-verified ensemble bundle without overwriting different existing files."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ensemble_candidate as scoring


def file_digest_bytes(name, content):
    if name.endswith(('.py','.json','.txt')):
        content=content.replace(b'\r\n',b'\n')
    return hashlib.sha256(content).hexdigest()


def restore(bundle, destination, expected_sha256):
    bundle, destination=Path(bundle),Path(destination).resolve()
    if scoring.digest(bundle)!=expected_sha256:
        raise ValueError('Bundle checksum does not match the trusted retention record')
    with zipfile.ZipFile(bundle) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)) or any(not (destination/n).resolve().is_relative_to(destination) for n in names):
            raise ValueError('Duplicate or unsafe archive member')
        expected=set([scoring.POLICY,*scoring.BOUND_SOURCE,*[f'models/ensemble-candidate-v1/forest_{s}.joblib' for s in scoring.SEEDS],
            'models/ensemble-candidate-v1/catboost.cbm','requirements.txt','LICENSE','THIRD_PARTY_NOTICES.md'])
        if set(names)!=expected or archive.testzip() is not None:
            raise ValueError('Unexpected or corrupt ensemble archive')
        policy=json.loads(archive.read(scoring.POLICY))
        content={n:archive.read(n) for n in names}
        for name,digest in policy['files_sha256'].items():
            if name not in content or file_digest_bytes(name,content[name])!=digest:
                raise ValueError('Archive member does not match the retained policy')
        for name,data in content.items():
            target=(destination/name).resolve()
            if target.exists():
                previous=target.read_bytes()
                if not name.endswith(('.joblib','.cbm')):
                    previous,data=previous.replace(b'\r\n',b'\n'),data.replace(b'\r\n',b'\n')
                if previous!=data:
                    raise ValueError(f'Refusing to overwrite a different existing file: {name}')
        for name,data in content.items():
            target=destination/name
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
    scoring.load_ensemble(destination)
    return {'files_checked':len(names),'bundle_sha256':expected_sha256,'retained_model_load_passed':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--destination',type=Path,default=scoring.ROOT)
    args=parser.parse_args()
    trusted=json.loads((scoring.ROOT/'docs/ensemble-retention-results.json').read_text(encoding='utf-8'))
    print(json.dumps(restore(args.bundle,args.destination,trusted['bundle_sha256'])))


if __name__=='__main__':
    main()
