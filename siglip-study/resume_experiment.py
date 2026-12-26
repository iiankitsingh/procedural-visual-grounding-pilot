"""Execution-only checkpoint wrapper for the frozen 120-scene experiment."""
from experiment import *
import os, tempfile
import importlib.metadata

HERE=Path(__file__).resolve().parent

def atomic_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp=Path(f.name)
        try:
            json.dump(obj,f,sort_keys=True,allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp,path)
            fd=os.open(path.parent,os.O_RDONLY)
            try: os.fsync(fd)
            finally: os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)

def identity(root, model_dir, prompts):
    frozen = {}
    for line in (HERE/"FROZEN_EXTENSION.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(HERE/name)!=digest: raise ValueError("extension integrity mismatch: "+name)
        frozen[name]=digest
    provenance=json.loads((model_dir/"manifest.json").read_text())
    if provenance!=json.loads((HERE/"model_provenance.json").read_text()):
        raise ValueError("model provenance mismatch")
    for name, record in provenance["files"].items():
        if sha256(model_dir/name)!=record["sha256"]: raise ValueError("model file mismatch: "+name)
    return {"files":frozen,"benchmark_manifest_sha256":sha256(root/"SHA256SUMS"),
            "model_manifest_sha256":sha256(model_dir/"manifest.json"),
            "selected_prompts":prompts,"threads":3,"platform":platform.system(),
            "machine":platform.machine(),"python":platform.python_version(),
            "packages":{name:importlib.metadata.version(name) for name in ("torch","transformers","numpy","scipy","Pillow","safetensors","sentencepiece","protobuf")}}

def encode_scene(root, split, prompt, benchmark, encoder):
    predictions,candidates=[],[]
    identifier = prompt["scene_id"]
    with Image.open(root/"dataset"/split/prompt["image"]) as f:
        image = np.asarray(f.convert("RGB"))
    crops, proposal = propose(image,benchmark)
    texts = prompt_texts(prompt["prompt"],benchmark)
    similarities = encoder.similarities(crops,texts)
    ranks = ranking_controls(proposal,prompt["prompt"],benchmark)
    ranks.update({"siglip_joint":int(np.argmax(similarities[:,0])),
                  "siglip_color_text":int(np.argmax(similarities[:,1])),
                  "siglip_shape_text":int(np.argmax(similarities[:,2]))})
    color,shape = benchmark.parse_prompt(prompt["prompt"])
    cls_scores = classical_scores(proposal,color,shape)
    for i,candidate in enumerate(proposal):
        candidates.append({"scene_id":identifier,**candidate,"siglip_joint_score":float(similarities[i,0]),
                           "siglip_color_text_score":float(similarities[i,1]),
                           "siglip_shape_text_score":float(similarities[i,2]),
                           "classical_score":cls_scores[i]})
    for method in METHODS:
        chosen = ranks.get(method,-1)
        point = (63,63) if chosen<0 else (proposal[chosen]["x"],proposal[chosen]["y"])
        predictions.append({"scene_id":identifier,"method":method,"cell":chosen,"x":point[0],"y":point[1]})

    return {"predictions":predictions,"candidates":candidates}

def checkpoint(path, identifier, identity_digest, factory):
    if path.exists():
        record=json.loads(path.read_text())
        if record["identity_sha256"]!=identity_digest or record["scene_id"]!=identifier:
            raise ValueError("checkpoint identity mismatch")
        content=record["payload"]
        if record["payload_sha256"]!=digest_object(content):
            raise ValueError("checkpoint digest mismatch")
    else:
        content=factory()
        atomic_json(path,{"scene_id":identifier,"identity_sha256":identity_digest,
                          "payload":content,"payload_sha256":digest_object(content)})
    if len(content["predictions"])!=len(METHODS) or len(content["candidates"])!=9:
        raise ValueError("checkpoint row count mismatch")
    if any(row["scene_id"]!=identifier for row in content["predictions"]+content["candidates"]):
        raise ValueError("checkpoint scene mismatch")
    return content

def digest_object(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()

def run_resume(root, model_dir, output):
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("output inside frozen benchmark")
    benchmark=load_benchmark(root)
    split,prompts=holdout(root)
    run_identity=identity(root,model_dir,prompts)
    identity_digest=digest_object(run_identity)
    output.mkdir(parents=True,exist_ok=True)
    (output/"checkpoints").mkdir(exist_ok=True)
    identity_path=output/"identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text())!=run_identity:
            raise ValueError("run identity mismatch")
    elif any((output/"checkpoints").iterdir()):
        raise ValueError("existing checkpoints without identity")
    else:
        atomic_json(identity_path,run_identity)
    selected={p["scene_id"]+".json" for p in prompts}
    if any(p.name not in selected for p in (output/"checkpoints").glob("*.json")):
        raise ValueError("unexpected checkpoint")
    metadata_path=output/"metadata.json"
    metadata={"status":"running","model_id":MODEL_ID,"model_revision":MODEL_REVISION,
              "model_safetensors_sha256":MODEL_SHA,"benchmark_original_commit":BENCHMARK_SHA,
              "benchmark_manifest_sha256":MANIFEST_SHA,"split":split,"scenes":len(prompts),
              "cpu_threads":3,"platform":platform.system(),"machine":platform.machine(),
              "python":platform.python_version(),"numpy":np.__version__,"execution_identity_sha256":identity_digest}
    atomic_json(metadata_path,metadata)
    start=time.perf_counter()
    encoder=None
    predictions,candidates=[],[]
    for count,prompt in enumerate(prompts,1):
        identifier=prompt["scene_id"]
        path=output/"checkpoints"/(identifier+".json")
        def compute():
            nonlocal encoder
            if encoder is None: encoder=Encoder(model_dir,benchmark,3)
            return encode_scene(root,split,prompt,benchmark,encoder)
        content=checkpoint(path,identifier,identity_digest,compute)
        # Restore original field ordering because atomic JSON serialization uses sorted keys.
        for row in content["candidates"]:
            fields=["scene_id","cell","x","y","area","estimated_color",*[f"iou_{s}" for s in benchmark.SHAPES],
                    "siglip_joint_score","siglip_color_text_score","siglip_shape_text_score","classical_score"]
            candidates.append({key:row[key] for key in fields})
        for row in content["predictions"]:
            predictions.append({key:row[key] for key in ("scene_id","method","cell","x","y")})
        if count==1 or count%10==0: print(f"persisted {count}/{len(prompts)} scenes, {time.perf_counter()-start:.1f}s",flush=True)
    write_csv(output/"predictions.csv",predictions)
    write_csv(output/"candidates.csv",candidates)
    score_saved(root,split,predictions,candidates,benchmark,output)
    import torch, transformers, scipy, PIL
    metadata.update(status="completed",model_parameters=encoder.parameters if encoder else 203155970,
                    torch=torch.__version__,transformers=transformers.__version__,scipy=scipy.__version__,
                    pillow=PIL.__version__,elapsed_seconds=time.perf_counter()-start,
                    prompt_sha256=sha256(root/"dataset"/split/"prompts.jsonl"))
    atomic_json(metadata_path,metadata)
    print("completed",len(prompts),"scenes",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,default=Path("model"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run_resume(args.benchmark,args.model_dir,args.output)
