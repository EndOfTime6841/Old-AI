#!/usr/bin/env python3
"""SCP-079 Tree bootstrap loader. Downloads missing starter modules only."""
from __future__ import annotations
import sys,time,urllib.error,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PACKAGE_DIR=ROOT/"v2"
REPOSITORY="EndOfTime6841/Old-AI"
BOOTSTRAP_REF="v2"
RAW_BASE=f"https://raw.githubusercontent.com/{REPOSITORY}/{BOOTSTRAP_REF}/v2"
STARTER_FILES=("__main__.py","vocabboot.py","network.py","connections.py","ingest.py","routing.py","runtime.py","neural.py","learning.py","selftalk.py","commands.py","lifecycle.py","legacy_commands.py","updater.py","brain_boot.py","input.py","thinking.py","speech.py","execution.py","calculations.py","agent.py","personality.py")
def ensure_package_init():
 # Python 3 supports namespace packages, but a tiny local initializer avoids
 # making a network download of this optional file a startup requirement.
 PACKAGE_DIR.mkdir(parents=True,exist_ok=True)
 init_file=PACKAGE_DIR/"__init__.py"
 if not init_file.exists():
  init_file.write_text('"""SCP-079 v2 package."""\n__version__ = "2.0.0"\n',encoding="utf-8")
def check_starters():
 return [PACKAGE_DIR/name for name in STARTER_FILES if not (PACKAGE_DIR/name).exists()]
def download_missing(paths):
 PACKAGE_DIR.mkdir(parents=True,exist_ok=True)
 for destination in paths:
  url=f"{RAW_BASE}/{destination.name}"; temporary=destination.with_name(destination.name+".download")
  print(f"[079] Missing {destination.relative_to(ROOT)}; downloading...")
  request=urllib.request.Request(url,headers={"User-Agent":"SCP-079-bootstrap"})
  last_error=None
  for attempt in range(3):
   try:
    with urllib.request.urlopen(request,timeout=30) as response: payload=response.read()
    if not payload: raise RuntimeError("GitHub returned an empty file")
    temporary.write_bytes(payload); temporary.replace(destination)
    last_error=None
    break
   except (OSError,urllib.error.URLError,RuntimeError) as exc:
    last_error=exc
    temporary.unlink(missing_ok=True)
    if attempt < 2:
     delay=2**(attempt+1)
     print(f"[079] Download failed ({exc}); retrying in {delay}s ({attempt+1}/2)...")
     time.sleep(delay)
  if last_error is not None:
   raise RuntimeError(f"Could not download {destination.name} after 3 attempts: {last_error}") from last_error
def main():
 PACKAGE_DIR.mkdir(parents=True,exist_ok=True)
 ensure_package_init()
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
