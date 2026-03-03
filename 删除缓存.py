# python
import tempfile, glob, os, shutil
tmp = tempfile.gettempdir()
cands = glob.glob(os.path.join(tmp, 'msi_memmap_*'))
print("找到:", cands)
for d in cands:
    shutil.rmtree(d, ignore_errors=True)