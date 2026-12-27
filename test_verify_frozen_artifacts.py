"""Ordinary integrity and historical documentation regression checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import verify_frozen_artifacts as v


class FrozenVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.root=Path(self.tmp.name)
        self.original_readme=b'original historical report\n'
        (self.root/'README.md').write_bytes(b'living research index\n')
        (self.root/'result.csv').write_bytes(b'a,b\n1,2\n')
        self.manifest=f'{v.digest(self.original_readme)}  ./README.md\n{v.digest((self.root/"result.csv").read_bytes())}  ./result.csv\n'.encode()
        (self.root/'SHA256SUMS').write_bytes(self.manifest)
    def tearDown(self):self.tmp.cleanup()
    def test_historical_readme_and_current_result(self):
        self.assertEqual(v.verify_entries(self.root,self.manifest,self.original_readme,2),(1,1))
    def test_original_readme_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'Original README digest differs'):
            v.verify_entries(self.root,self.manifest,b'not original',2)
    def test_current_result_mismatch_or_missing_rejected(self):
        (self.root/'result.csv').write_bytes(b'changed result')
        with self.assertRaisesRegex(ValueError,'Original artifact missing or changed'):
            v.verify_entries(self.root,self.manifest,self.original_readme,2)
        (self.root/'result.csv').unlink()
        with self.assertRaisesRegex(ValueError,'Original artifact missing or changed'):
            v.verify_entries(self.root,self.manifest,self.original_readme,2)
    def test_missing_living_readme_rejected(self):
        (self.root/'README.md').unlink()
        with self.assertRaisesRegex(ValueError,'Living README is missing'):
            v.verify_entries(self.root,self.manifest,self.original_readme,2)
    def test_changed_manifest_and_original_mismatch_rejected(self):
        def blob(root,path):return self.manifest if path=='SHA256SUMS' else self.original_readme
        with patch.object(v,'git_blob',side_effect=blob),patch.object(v,'ORIGINAL_MANIFEST_SHA',v.digest(self.manifest)),patch.object(v,'ORIGINAL_ENTRIES',2):
            (self.root/'SHA256SUMS').write_bytes(self.manifest+b'changed')
            with self.assertRaisesRegex(ValueError,'Historical checksum manifest changed'):v.verify(self.root)
        with patch.object(v,'git_blob',return_value=b'wrong historical manifest'):
            with self.assertRaisesRegex(ValueError,'Pinned historical manifest digest differs'):v.verify(self.root)
    def test_missing_original_object_fails(self):
        with patch.object(v.subprocess,'check_output',side_effect=OSError('git unavailable')):
            with self.assertRaisesRegex(ValueError,'Original Git object is required'):v.git_blob(self.root,'README.md')

if __name__=='__main__':unittest.main()
