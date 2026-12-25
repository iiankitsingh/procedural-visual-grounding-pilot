import hashlib
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import factorial as f

class FactorialTests(unittest.TestCase):
    def test_frozen_v1_source(self):
        for fname,key in [("grounding.py","v1_grounding_sha256"),("PROTOCOL.md","v1_protocol_sha256")]:
            self.assertEqual(hashlib.sha256((f.ROOT/"v1"/fname).read_bytes()).hexdigest(),f.CONFIG[key])
    def test_deterministic_paired_layouts(self):
        layout=f.base_layout("dev",0,0)
        self.assertEqual(layout,f.base_layout("dev",0,0))
        self.assertNotEqual(layout["geometry_sha256"],f.base_layout("test",0,0)["geometry_sha256"])
        for bits in f.BITS:
            a=f.render(layout,bits); b=f.render(layout,bits)
            for aa,bb in zip(a[:3],b[:3]):np.testing.assert_array_equal(aa,bb)
            self.assertEqual(a[3:],b[3:])
            self.assertEqual(a[4]["geometry_sha256"],layout["geometry_sha256"])
            self.assertEqual(len({(x["color"],x["shape"]) for x in a[4]["objects"]}),8)
    def test_independent_factor_streams_and_masks(self):
        layout=f.base_layout("dev",2,0)
        variants=[f.render(layout,b) for b in f.BITS]
        a=variants[0]
        for i,b in enumerate(f.BITS):
            x=variants[i]
            for attr in ("geometry_sha256","rotation_draw_deg","photometric_draw","noise_draw_sha256"):
                self.assertEqual(x[4][attr],a[4][attr])
            if b[0]==b[3]==0:
                np.testing.assert_array_equal(x[1],a[1])
                np.testing.assert_array_equal(x[2],a[2])
        self.assertTrue(any(x[4]["occlusion"] and x[4]["visible_fraction"]<1 for x in variants))
    def test_prediction_interface_without_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);d=root/"workdata"/"dev";(d/"images").mkdir(parents=True)
            rgb,_,_,p,_=f.render(f.base_layout("dev",0,1),(0,0,0,0))
            Image.fromarray(rgb).save(d/p["image"])
            (d/"prompts.jsonl").write_text(json.dumps(p)+"\n")
            # No annotation files exist. Prediction stage therefore cannot read them.
            with patch.object(f,"ROOT",root):
                f.predict_split("dev")
                self.assertTrue((root/"results/dev_predictions.csv").is_file())
                self.assertFalse((d/"annotations.jsonl").exists())
    def test_bank_clean_prediction_and_candidate_diagnostic(self):
        rgb,_,visible,p,_=f.render(f.base_layout("dev",5,0),(0,0,0,0))
        for fn in (lambda image,prompt:f.v1.predict(image,prompt,"color_shape"),f.bank_predict):
            point,fallback=fn(rgb,p["prompt"])
            self.assertFalse(fallback)
            self.assertTrue(visible[point[1],point[0]])
        d=f.diagnostics(rgb,p["prompt"],visible)
        self.assertEqual(d["oracle_candidate_point_hit"],1)
        self.assertGreater(d["target_component_coverage"],0.99)
    def test_mask_hash_uses_canonical_logical_pixels(self):
        rgb,full,visible,p,a=f.render(f.base_layout("dev",0,0),(0,0,0,0))
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"mask.png"
            for mask,key in ((full,"full_sha256"),(visible,"visible_sha256")):
                Image.fromarray(mask.astype(np.uint8)*255).save(path)
                decoded=np.asarray(Image.open(path))>0
                np.testing.assert_array_equal(decoded,mask)
                self.assertEqual(hashlib.sha256(decoded.astype(np.uint8).tobytes()).hexdigest(),a[key])

    def test_template_bank_fixed(self):
        self.assertEqual(f.CONFIG["rotation_template_degrees"],[-45,-30,-15,0,15,30,45])
        self.assertEqual(len(f.BANK["triangle"]),7)
        np.testing.assert_array_equal(f.BANK["triangle"][3],f.v1.TEMPLATES["triangle"])

if __name__=="__main__":unittest.main()
