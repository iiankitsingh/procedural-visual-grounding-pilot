import math
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from archive_angle_replay import ArchivedRotationDraw,archived_angles,independently_archived_angles,install_archive_angle_replay,blank_stats

class ReplayControls(unittest.TestCase):
    def test_exact_draw_and_unused(self):
        d=ArchivedRotationDraw({2:0.12345678901234567,7:-0.2})
        v=d.uniform(-math.pi/4,math.pi/4,8)
        self.assertEqual(v[2],0.12345678901234567);self.assertEqual(v[7],-0.2);self.assertEqual(v[0],0)
        with self.assertRaises(ValueError):d.uniform(-math.pi/4,math.pi/4,8)
    def test_wrong_draw_rejected(self):
        with self.assertRaises(ValueError):ArchivedRotationDraw({}).uniform(-1,1,8)
    def test_archive_angle_consistency(self):
        path=Path(__file__).resolve().parents[1]/'absent-object-abstention'/'results'
        d=archived_angles(path/'dev_annotations.jsonl','dev');t=archived_angles(path/'test_annotations.jsonl','test')
        self.assertEqual((len(d),len(t)),(36,72));self.assertEqual(sum(map(len,d.values()))+sum(map(len,t.values())),588)
        self.assertEqual(d,independently_archived_angles(path/'dev_annotations.jsonl','dev'));self.assertEqual(t,independently_archived_angles(path/'test_annotations.jsonl','test'))
    def test_lazy_split_and_rng_restoration(self):
        calls=[]
        class FakeDraw:
            def uniform(self,low,high,size):return np.zeros(size)
        def rng(sp,ref,rep,stream):calls.append((sp,stream));return FakeDraw()
        renderer=types.SimpleNamespace(rng=rng)
        def original_render(base,cond,var):
            first=renderer.rng(base['split'],base['ref'],base['rep'],1).uniform(-math.pi/4,math.pi/4,8)
            renderer.rng(base['split'],base['ref'],base['rep'],2)
            return first
        renderer.render=original_render;stats=blank_stats()
        with patch('archive_angle_replay.archived_angles',return_value={(0,0):{4:.125}}) as loader:
            install_archive_angle_replay(renderer,Path('/fake'),stats)
            base={'split':'dev','ref':0,'rep':0}
            renderer.render(base,'clean','present');loader.assert_not_called()
            value=renderer.render(base,'rotate','present');self.assertEqual(value[4],.125)
            loader.assert_called_once_with(Path('/fake/dev_annotations.jsonl'),'dev');self.assertIs(renderer.rng,rng)
            renderer.render(base,'joint','present');loader.assert_called_once();self.assertIs(renderer.rng,rng)
            self.assertEqual(stats['layouts'],1);self.assertEqual(stats['used_archived_angle_slots'],1);self.assertEqual(stats['fresh_draw_difference_slots'],1);self.assertEqual(stats['rotation_scene_reconstructions'],2)
    def test_conflicting_slot_rejected(self):
        import json
        with TemporaryDirectory() as root:
            p=Path(root)/'a.jsonl';a={'split':'dev','condition':'rotate','reference':0,'replicate':0,'objects':[{'shape':'square','index':0,'angle_rad':.1}]};b={**a,'condition':'joint','objects':[{'shape':'square','index':0,'angle_rad':.2}]}
            p.write_text(json.dumps(a)+'\n'+json.dumps(b)+'\n')
            with self.assertRaisesRegex(ValueError,'Conflicting exact'):archived_angles(p,'dev')

if __name__=='__main__':unittest.main()
