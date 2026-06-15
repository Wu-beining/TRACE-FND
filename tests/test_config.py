from trace_fnd.config import load_config


def test_default_config_points_to_external_data_paths():
    cfg = load_config("configs/default.yaml")

    assert cfg.data.train_path == "data/train.jsonl"
    assert cfg.data.val_path == "data/val.jsonl"
    assert cfg.data.test_path == "data/test.jsonl"
    assert cfg.data.image_root == "data/images"


def test_default_config_uses_pretrained_encoder_backends():
    cfg = load_config("configs/default.yaml")

    assert cfg.encoders.backend == "hf"
    assert cfg.encoders.image_backend == "clip"
