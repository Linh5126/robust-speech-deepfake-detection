from pathlib import Path
from src.datasets import build_asvspoof_manifests
from src.engine import train, evaluate
from .test_pipeline import fixture_asv


def test_tiny_training(tmp_path):
    fixture_asv(tmp_path)
    manifests = build_asvspoof_manifests(tmp_path, tmp_path/'manifest')
    model_path = train(manifests, tmp_path/'experiments', tag='baseline', epochs=1,
                       workers=0, batch_size=2, max_train=4, dev_limit=4)
    assert model_path.exists()
    _, summary = evaluate(model_path, manifests['eval'], batch_size=2,
                          workers=0, out_dir=tmp_path/'results')
    assert summary['n'] == 4
