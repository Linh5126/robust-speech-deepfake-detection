import numpy as np
import pytest
import torch
from src.aasist import Model, AASIST_CONFIG
from src.engine import assert_model_finite
from src.metrics import eer


def test_nan_scores_rejected():
    with pytest.raises(ValueError, match='finite scores'):
        eer([0, 1], [0., float('nan')])


def test_inf_scores_rejected():
    with pytest.raises(ValueError, match='finite scores'):
        eer([0, 1], [0., float('inf')])


def test_nan_weights_rejected():
    model = Model(AASIST_CONFIG)
    with torch.no_grad():
        model.out_layer.weight[0, 0] = float('nan')
    with pytest.raises(FloatingPointError, match='non-finite parameter'):
        assert_model_finite(model, 'test')


def test_nan_bn_buffer_rejected():
    model = Model(AASIST_CONFIG)
    with torch.no_grad():
        model.first_bn.running_mean[0] = float('nan')
    with pytest.raises(FloatingPointError, match='non-finite buffer'):
        assert_model_finite(model, 'test')


def test_fp32_resume_two_sessions(tmp_path):
    from src.datasets import build_asvspoof_manifests
    from src.engine import train
    from .test_pipeline import fixture_asv
    fixture_asv(tmp_path)
    manifests = build_asvspoof_manifests(tmp_path, tmp_path / 'manifest')
    base = tmp_path / 'experiments'
    train(manifests, base, tag='baseline', epochs=2, run_epochs=1,
          batch_size=2, workers=0, max_train=4, dev_limit=4)
    ck1 = torch.load(base / 'baseline' / 'last.pt', map_location='cpu', weights_only=False)
    assert ck1['epoch'] == 1
    train(manifests, base, tag='baseline', epochs=2, run_epochs=1,
          batch_size=2, workers=0, max_train=4, dev_limit=4)
    ck2 = torch.load(base / 'baseline' / 'last.pt', map_location='cpu', weights_only=False)
    assert ck2['epoch'] == 2
    assert (base / 'baseline' / 'best.pt').is_file()
