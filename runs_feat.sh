#!/bin/bash
# Признаки кусками в отдельных процессах с повтором: bash runs_feat.sh <data.parquet> <out.parquet> [chunk]
data=$1; out=$2; chunk=${3:-2000}
n=$(.venv_pred/bin/python -c "import pandas as pd; print(len(pd.read_parquet('$data')))")
parts=$(( (n + chunk - 1) / chunk ))
mkdir -p "$out.parts"
for ((k=0; k<parts; k++)); do
  for try in 1 2 3 4 5; do
    [ -f "$out.parts/$k.parquet" ] && break
    timeout 400 .venv_pred/bin/python src/feat_dump.py --data "$data" --chunk $chunk --part $k --out "$out.parts/$k.parquet" > /dev/null 2>&1 || echo "retry part $k ($try)"
  done
done
.venv_pred/bin/python -c "
import pandas as pd, glob
ps = sorted(glob.glob('$out.parts/*.parquet'), key=lambda p: int(p.rsplit('/', 1)[1].split('.')[0]))
pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True).to_parquet('$out', index=False)
print('$out', len(ps), '$parts')
"
