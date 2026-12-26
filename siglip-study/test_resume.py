import json, tempfile, unittest
from pathlib import Path
from resume_experiment import checkpoint,digest_object
from experiment import METHODS
class CheckpointTests(unittest.TestCase):
    def test_interruption_resume_identity_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"scene.json"
            payload={"predictions":[{"scene_id":"scene","method":m} for m in METHODS],"candidates":[{"scene_id":"scene","cell":i} for i in range(9)]}
            def interrupted(): raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt): checkpoint(path,"scene","identity",interrupted)
            self.assertFalse(path.exists())
            self.assertEqual(checkpoint(path,"scene","identity",lambda:payload),payload)
            self.assertEqual(checkpoint(path,"scene","identity",interrupted),payload)
            with self.assertRaises(ValueError): checkpoint(path,"scene","different",interrupted)
            record=json.loads(path.read_text()); record["payload"]["candidates"][0]["cell"]=3
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError): checkpoint(path,"scene","identity",interrupted)
    def test_frozen_per_scene_body(self):
        p=Path(__file__).parent
        frozen=(p/"experiment.py").read_text()
        expected=frozen[frozen.index('        identifier = prompt["scene_id"]'):frozen.index('        if count==1 or count%10==0:')]
        self.assertIn("\n".join(line[4:] for line in expected.splitlines()),(p/"resume_experiment.py").read_text())
