"""Export/restore a fixed allowlist of frozen local artifacts, without rescoring."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.decision_policy import ROOT,digest,verify_policy,versions

FILES = ('models/policy_v1/model.joblib','data/splits/manifest.json',
         'reports/final_assessment/policy_v1.attempt.json','reports/final_assessment/results.json')


def content_hash(name,content):
    if Path(name).suffix in {'.py','.json','.txt'}:
        content = content.replace(b'\r\n',b'\n')
    return hashlib.sha256(content).hexdigest()


def validate_payload(root,metadata,payload):
    if metadata.get('format_version')!=1 or set(payload)!=set(FILES):
        raise ValueError('Unsupported bundle contents')
    policy = json.loads((root/'configs/policy_v1.json').read_text())
    recorded = json.loads((root/'docs/final-results.json').read_text())
    policy_hash = digest(root/'configs/policy_v1.json')
    if metadata['policy_sha256']!=policy_hash or recorded['policy_sha256']!=policy_hash:
        raise ValueError('Bundle does not belong to the recorded frozen policy')
    if policy['versions']!=versions():
        raise ValueError('Restore in the documented frozen environment')
    for name,content in payload.items():
        if content_hash(name,content)!=metadata['files_sha256'][name]:
            raise ValueError('Bundle payload checksum mismatch')
    for name in FILES[:2]:
        if content_hash(name,payload[name])!=policy['files_sha256'][name]:
            raise ValueError('Model or manifest differs from frozen policy')
    result = json.loads(payload[FILES[3]])
    marker = json.loads(payload[FILES[2]])
    if result!=recorded or marker['status']!='complete' or marker['policy_sha256']!=policy_hash:
        raise ValueError('Completed-assessment record differs')
    if marker['results_sha256']!=content_hash(FILES[3],payload[FILES[3]]):
        raise ValueError('Assessment completion checksum differs')
    # Check every existing tracked input before creating any local artifact.
    for name,expected in policy['files_sha256'].items():
        if name not in FILES and digest(root/name)!=expected:
            raise ValueError(f'Frozen source/configuration differs: {name}')


def export_bundle(root,path):
    verify_policy(root)
    payload = {name:(root/name).read_bytes() for name in FILES}
    metadata = {'format_version':1,'policy_sha256':digest(root/'configs/policy_v1.json'),
                'files_sha256':{name:content_hash(name,content) for name,content in payload.items()}}
    validate_payload(root,metadata,payload)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as output, zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('bundle.json',json.dumps(metadata,indent=2)+'\n')
        for name,content in payload.items():
            archive.writestr(name,content)
    return metadata


def restore_bundle(root,path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries)!=len(FILES)+1 or {item.filename for item in entries}!=set(FILES)|{'bundle.json'}:
            raise ValueError('Bundle contains unexpected or duplicate paths')
        if sum(item.file_size for item in entries)>64*1024*1024:
            raise ValueError('Bundle exceeds expected size')
        metadata = json.loads(archive.read('bundle.json'))
        payload = {name:archive.read(name) for name in FILES}
    validate_payload(root,metadata,payload)
    for name,content in payload.items():
        target = (root/name).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ValueError('Invalid restoration target')
        if target.exists() and digest(target)!=content_hash(name,content):
            raise FileExistsError(f'Existing artifact differs; no files overwritten: {name}')
    for name,content in payload.items():
        target = root/name
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as output:
                output.write(content)
    verify_policy(root)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['export','restore'])
    parser.add_argument('bundle',type=Path)
    args = parser.parse_args()
    metadata = (export_bundle if args.action=='export' else restore_bundle)(ROOT,args.bundle)
    print(json.dumps({'action':args.action,'policy_sha256':metadata['policy_sha256'],
                      'artifact_count':len(FILES),'bundle':str(args.bundle)},indent=2))


if __name__ == '__main__':
    main()
