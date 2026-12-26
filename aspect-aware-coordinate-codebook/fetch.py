import argparse, hashlib, json, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
REV="210e78d3844251110bff86c95835ebd37a6930fa"
OS_URL="https://raw.githubusercontent.com/xlang-ai/OSWorld-G/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json"
OS_SHA="8d8f210461a16702b99410658b605708f963b70aa5fc03fca897b4bafd9e3962"
def get(url,path,digest):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=urllib.request.urlopen(url,timeout=60).read()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError(f"checksum mismatch: {path}")
    path.write_bytes(raw)
def main():
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);a=p.parse_args()
    manifest=json.loads(Path(__file__).with_name("screenspot-source-manifest.json").read_text())
    jobs=[("https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/"+REV+"/"+i["path"],a.data/"screenspot"/i["path"],i["sha256"]) for i in manifest]
    jobs.append((OS_URL,a.data/"osworld.json",OS_SHA))
    with ThreadPoolExecutor(5) as ex:list(ex.map(lambda j:get(*j),jobs))
if __name__=="__main__":main()
