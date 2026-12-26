"""Fetch only the pinned public geometry and scoring references; verify before installing."""
import hashlib
import pathlib
import sys
import urllib.request
from study import SHA
from audit import HASHES
OSW="https://raw.githubusercontent.com/xlang-ai/OSWorld-G/daa6bd8e0e629f0917ad2984df930bf0bd967540/"
OLMO="https://raw.githubusercontent.com/allenai/olmo-eval/cee14eda9f9fb8d99376e8756dbd8a7fba2414e1/src/olmo_eval/evals/vision/scoring/"
SOURCES={
 "annotations.json":(OSW+"benchmark/OSWorld-G.json",SHA),
 "official_eval.py":(OSW+"evaluation/eval.py",HASHES["official_eval.py"]),
 "olmo_scoring.py":(OLMO+"gui_grounding.py",HASHES["olmo_scoring.py"]),
 "count_parsing.py":(OLMO+"count_parsing.py",HASHES["count_parsing.py"]),
}
def main():
    dest=pathlib.Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
    for name,(url,digest) in SOURCES.items():
        path=dest/name
        if path.exists():
            data=path.read_bytes()
        else:
            with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError(f"Unexpected bytes for {name}")
        if not path.exists():path.write_bytes(data)
        print(name,digest)
if __name__=="__main__":
    main()
