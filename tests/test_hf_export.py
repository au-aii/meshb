import json
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.export_hf_demo import ROOT,verify_meshb_identity,export


class HFExportTests(unittest.TestCase):
    def test_export_refuses_to_replace_generated_assets(self):
        with self.assertRaisesRegex(ValueError,'already exist'):
            export(ROOT/'spaces/meshb')

    def test_frozen_meshb_rejects_changed_template(self):
        portable=json.loads((ROOT/'runs/holdout_f1/portable_students.json').read_text())
        with patch('scripts.export_hf_demo.bank_info',return_value={}):
            with self.assertRaisesRegex(ValueError,'templates'):
                verify_meshb_identity(ROOT,{},portable)

    def test_public_assets_have_no_local_paths_and_correct_fingerprints(self):
        folder=ROOT/'spaces/meshb'
        manifest=json.loads((folder/'manifest.json').read_text())
        for name,expected in manifest['files'].items():
            data=(folder/name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),expected)
            if name.endswith('.json'):
                self.assertNotIn('C:\\Users',data.decode())
                self.assertNotIn('C:/Users',data.decode())

    def test_published_examples_keep_original_truths_and_metrics(self):
        public=json.loads((ROOT/'spaces/meshb/examples.json').read_text())
        source=json.loads((ROOT/'runs/surrogate_s0_verified/results.json').read_text())
        self.assertEqual(len(public['examples']),48)
        self.assertEqual(public['summary'],source['summary'])
        for key,row in public['examples'].items():
            self.assertEqual(row['truth'],source['cases'][key]['truth'])
            for method,value in row['methods'].items():
                self.assertEqual(value['prediction'],source['cases'][key]['methods'][method]['prediction'])
                self.assertEqual(value['errors'],source['cases'][key]['methods'][method]['errors'])


if __name__=='__main__':
    unittest.main()
