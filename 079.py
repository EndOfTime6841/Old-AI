#!/usr/bin/env python3
"""SCP-079 Tree bootstrap loader. Downloads missing starter modules only."""
from __future__ import annotations
import os,sys,urllib.error,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PACKAGE_DIR=ROOT/"v2"
REPOSITORY="EndOfTime6841/Old-AI"
BOOTSTRAP_REF="v2"
RAW_BASE=f"https://raw.githubusercontent.com/{REPOSITORY}/{BOOTSTRAP_REF}/v2"
STARTER_FILES=("__init__.py","__main__.py","vocabboot.py","network.py","connections.py","ingest.py","routing.py","runtime.py","neural.py","learning.py","selftalk.py","commands.py","lifecycle.py","legacy_commands.py","updater.py","brain_boot.py","input.py","thinking.py","speech.py","execution.py","calculations.py")
def check_starters():
 return [PACKAGE_DIR/name for name in STARTER_FILES if not (PACKAGE_DIR/name).exists()]
def download_missing(paths):
 PACKAGE_DIR.mkdir(parents=True,exist_ok=True)
 for destination in paths:
  url=f"{RAW_BASE}/{destination.name}"; temporary=destination.with_name(destination.name+".download")
  print(f"[079] Missing {destination.relative_to(ROOT)}; downloading...")
  try:
   request=urllib.request.Request(url,headers={"User-Agent":"SCP-079-bootstrap"})
   with urllib.request.urlopen(request,timeout=30) as response: payload=response.read()
   if not payload: raise RuntimeError("GitHub returned an empty file")
   temporary.write_bytes(payload); temporary.replace(destination)
  except (OSError,urllib.error.URLError,RuntimeError) as exc:
   temporary.unlink(missing_ok=True); raise RuntimeError(f"Could not download {destination.name}: {exc}") from exc
def main():
 # The iSH standalone launcher sets this flag: every v2 module is bundled,
 # so the executable must not attempt network bootstrap downloads.
 standalone = os.environ.get("079_STANDALONE") == "1"
 if not standalone:
  PACKAGE_DIR.mkdir(parents=True,exist_ok=True)
  missing=check_starters()
  if missing: download_missing(missing)
  missing=check_starters()
  if missing: raise RuntimeError("Still missing after download: "+", ".join(x.name for x in missing))
 if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
 from v2.vocabboot import bootstrap
 bootstrap()
 from v2.__main__ import main as run_v2
 if len(sys.argv)==1: sys.argv.append("run")
 run_v2()
if __name__=="__main__":
 try: main()
 except Exception as exc:
  print(f"[079] Startup failed: {exc}",file=sys.stderr); raise SystemExit(1)
