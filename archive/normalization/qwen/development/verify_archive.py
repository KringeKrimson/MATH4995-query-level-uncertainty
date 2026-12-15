"""Validate a downloaded Qwen development archive before extracting it locally."""
import argparse
import hashlib
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath


def verify(archive, receipt, destination):
    expected=json.loads(receipt.read_text())
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert archive.stat().st_size==expected['archive_bytes'] and digest==expected['archive_sha256']
    assert expected['analysis_lock_sha256']=='38415af7fe32a76a61807e79702096cfe8cb2f04700dc17d77b94e4bc98d4826'
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();assert len(names)==len(set(names))
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            assert not p.is_absolute() and '..' not in p.parts and p.parts[0]=='math4995-qwen-development100-v1'
            assert not stat.S_ISLNK(info.external_attr>>16)
        assert sum(i.file_size for i in z.infolist())<2*2**30
        assert z.testzip() is None
        assert not destination.exists(), 'Never merge captures'
        destination.mkdir(mode=0o700,parents=True)
        z.extractall(destination)
    result=dict(status='QWEN_DEV100_ARCHIVE_SHA_CRC_PATHS_PASS',archive_sha256=digest,
                archive_bytes=archive.stat().st_size,members=len(names),duplicate_members=False,
                total_uncompressed_bytes=sum(i.file_size for i in z.infolist()))
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['archive','receipt','destination']:p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();verify(args.archive,args.receipt,args.destination)
