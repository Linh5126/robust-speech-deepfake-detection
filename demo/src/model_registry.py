"""Load only the checkpoints associated with the measured development thresholds."""
from pathlib import Path
import json
import torch
from .inference_app import audio_hash, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def load_models(device='cpu', allow_partial=False, root=ROOT):
    root = Path(root)
    specs = json.loads((root/'configs/models.json').read_text(encoding='utf-8'))['models']
    models, records, missing = {}, [], []
    for key, spec in specs.items():
        path = root/spec['checkpoint']
        if not path.is_file():
            if spec['required']:
                missing.append(spec['checkpoint'])
            continue
        digest = audio_hash(path)
        expected = spec['sha256']
        if expected and digest != expected:
            raise ValueError(f"{path.name}: SHA-256 không khớp checkpoint đã đánh giá.\nThực tế: {digest}\nYêu cầu: {expected}\nHãy tải đúng phiên bản; không bỏ kiểm tra hash.")
        ck = torch.load(str(path), map_location='cpu', weights_only=True)
        cfg = ck.get('config', {})
        for field in ('tag', 'seed', 'cons_weight'):
            wanted = spec.get(field)
            if wanted is not None and cfg.get(field) != wanted:
                raise ValueError(f'{path.name}: {field}={cfg.get(field)!r}; cần {wanted!r}')
        epoch = ck.get('epoch')
        del ck
        models[key] = load_checkpoint(spec['name'], path, device, spec['threshold'])
        records.append({'Mô hình': spec['name'], 'Epoch': epoch, 'Seed': spec['seed'],
                        'Ngưỡng Dev': spec['threshold'], 'SHA-256': digest,
                        'Xác minh': 'Khớp benchmark' if expected else 'Đúng tag/seed; chưa có hash tham chiếu'})
    if missing and not allow_partial:
        raise FileNotFoundError('Thiếu checkpoint bắt buộc:\n'+'\n'.join(missing)+'\nXem README hoặc dùng --allow-partial để thử hai mô hình có sẵn.')
    if not models:
        raise FileNotFoundError('Không có checkpoint hợp lệ.')
    return models, records, missing
