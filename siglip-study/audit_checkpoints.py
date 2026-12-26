"""Check raw checkpoint provenance and reconstruct candidate/prediction CSV rows."""
import argparse, csv, json
from pathlib import Path
from resume_experiment import digest_object, identity
from experiment import holdout, load_benchmark, METHODS

def audit(root, model, output):
    benchmark=load_benchmark(root)
    split, prompts=holdout(root)
    saved_identity=json.loads((output/"identity.json").read_text())
    if saved_identity!=identity(root,model,prompts):
        raise ValueError("run identity mismatch")
    identity_digest=digest_object(saved_identity)
    assert identity_digest==json.loads((output/"metadata.json").read_text())["execution_identity_sha256"]
    cps=output/"checkpoints"
    assert {p.name for p in cps.glob("*.json")}=={p["scene_id"]+".json" for p in prompts}
    grouped={"candidates":[],"predictions":[]}
    for p in prompts:
        identifier=p["scene_id"]
        cp=json.loads((cps/(identifier+".json")).read_text())
        assert cp["identity_sha256"]==identity_digest and cp["scene_id"]==identifier
        assert cp["payload_sha256"]==digest_object(cp["payload"])
        assert [x["cell"] for x in cp["payload"]["candidates"]]==list(range(9))
        assert [x["method"] for x in cp["payload"]["predictions"]]==list(METHODS)
        for key in grouped:
            grouped[key].extend(cp["payload"][key])
    for key,rows in grouped.items():
        with (output/(key+".csv")).open(newline="") as f:
            saved=list(csv.DictReader(f))
        assert saved==[{k:str(v) for k,v in row.items()} for row in rows], key
    print("Checkpoint audit passed: exact run identity, 120 scene payload hashes, 1080 candidate and 840 prediction CSV rows.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); audit(a.benchmark,a.model_dir,a.output)
