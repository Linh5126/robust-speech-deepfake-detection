"""Run on Kaggle with ASVspoof 2019 LA attached, no GPU needed."""
from pathlib import Path
import csv
import random
import zipfile

ASV_ROOT = Path('/kaggle/input/datasets/llnhins/asvspoof-2019-la')
OUT_ZIP = Path('/kaggle/working/demo_samples.zip')
SAMPLES_PER_CLASS = 6
SEED = 1234


def export_samples(root, target, count=6, seed=1234):
    if not root.is_dir():
        raise FileNotFoundError(f'Add dataset ASVspoof trước: {root}')
    protocols = sorted(p for p in root.rglob('*.txt') if 'cm.eval.' in p.name.lower() and 'LA' in p.name.upper())
    if len(protocols)!=1:
        raise ValueError(f'Cần đúng một protocol LA eval: {protocols}')
    groups = {'bonafide': [], 'spoof': []}
    seen=set()
    for line in protocols[0].read_text(encoding='utf-8').splitlines():
        t=line.split()
        if len(t)>=5 and t[-1].lower() in groups:
            if t[1] in seen:
                raise ValueError('ID trùng trong protocol: '+t[1])
            seen.add(t[1]);groups[t[-1].lower()].append((t[1],t[-2]))
    rng=random.Random(seed)
    picked=[(uid,label,attack) for label,items in groups.items() for uid,attack in rng.sample(items,count)]
    wanted={uid for uid,_,_ in picked}; index={}
    for p in root.rglob('*.flac'):
        if p.stem in wanted:
            if p.stem in index: raise ValueError(f'FLAC trùng ID {p.stem}')
            index[p.stem]=p
    if wanted-set(index): raise FileNotFoundError(f'Không đủ audio: {wanted-set(index)}')
    target.parent.mkdir(parents=True,exist_ok=True)
    import io
    manifest=io.StringIO(); writer=csv.writer(manifest)
    writer.writerow(['id','label','attack','split','path'])
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for uid,label,attack in picked:
            name=f'samples/{label}/{uid}.flac';z.write(index[uid],name)
            writer.writerow([uid,label,attack,'eval',name])
        z.writestr('samples/manifest.csv',manifest.getvalue())
    print(f'{target}: {len(picked)} audio ({count} thật + {count} giả).')
    print('Chọn ngẫu nhiên cố định từ protocol, không lọc theo dự đoán. Không dùng làm benchmark mới.')
    return target

if __name__=='__main__':
    export_samples(ASV_ROOT,OUT_ZIP,SAMPLES_PER_CLASS,SEED)
