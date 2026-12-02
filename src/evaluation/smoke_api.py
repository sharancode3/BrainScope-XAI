"""Exercise selected-model API handlers using only a validation image."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

import src.api.app as api
from src.inference.pipeline import ROOT, encode_image
from src.data.dataset import BrainMRIDataset
from src.models.resnet import create_model
from src.explainability.gradcam import GradCAM
import torch


def main():
    print("Starting API smoke check", flush=True)
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    validation = manifest[manifest["split"] == "validation"]
    print("Loaded fixed validation manifest", flush=True)
    api.engine = api.MRIAnalysisEngine.get_instance()
    client = TestClient(api.app)
    assert client.get('/api/health').json()['models_loaded'] == ['selected']
    assert client.get('/api/metrics').json()['selected_model']['checkpoint'].endswith('resnet18_frozen_winner.pth')
    assert client.get('/results/comparison/all_confusion_matrices.png').headers['content-type'] == 'image/png'
    assert client.post('/api/analyze', files={'file': ('bad.jpg', b'corrupted' * 32)}).status_code == 400
    assert api.health_check()["models_loaded"] == ["selected"]
    assert api.get_research_metrics()["selected_model"]["score_type"] == "uncalibrated_softmax"
    gallery = api.get_sample_images()
    print("Read health, metrics, and validation gallery", flush=True)
    assert len(gallery) == 12
    validation_paths = {str(ROOT / p) for p in validation.image_path}
    assert all(sample["path"] in validation_paths for sample in gallery)
    jpeg = Path(gallery[0]['path']).read_bytes()
    truncated = client.post('/api/analyze', files={'file': ('partial.jpg', jpeg[:len(jpeg) // 2])})
    assert truncated.status_code == 400 and 'corrupted' in truncated.json()['detail']
    internal_test_path = str(ROOT / manifest[manifest["split"] == "test"].iloc[0].image_path)
    try:
        api.analyze_sample(api.SampleAnalysisRequest(sample_path=internal_test_path))
    except HTTPException as exc:
        assert exc.status_code == 403
    else:
        raise AssertionError("The sample endpoint accepted an internal test image")
    result = api.analyze_sample(api.SampleAnalysisRequest(sample_path=gallery[0]["path"]))
    print("Completed sample analysis", flush=True)
    assert list(result["models"]) == ["selected"]
    assert result["models"]["selected"]["score_type"] == "uncalibrated_softmax"
    assert set(result['reference_models']) == {'he', 'clahe'}
    heatmaps = [result['models']['selected']['visualizations']['heatmap_b64']]
    for key in ('he', 'clahe'):
        legacy = BrainMRIDataset(ROOT / 'Dataset/splits/splits.csv', 'validation', key.upper())
        path = Path(gallery[0]['path']).relative_to(ROOT).as_posix()
        index = legacy.data.index[legacy.data.image_path == path][0]
        tensor, label = legacy[index]
        assert result['class_names'][label.item()] == gallery[0]['class_name']
        reference = create_model(num_classes=4, pretrained=False).eval()
        reference.load_state_dict(torch.load(ROOT / f'checkpoints/resnet18_{key}.pth', map_location='cpu', weights_only=True))
        expected, logits = GradCAM(reference, reference.layer4[-1]).generate(tensor.unsqueeze(0))
        actual = result['reference_models'][key]
        assert actual['predicted_class'] == result['class_names'][logits.argmax().item()]
        encoded = encode_image(cv2.applyColorMap(np.uint8(255 * expected), cv2.COLORMAP_JET))
        assert actual['visualizations']['heatmap_b64'] == encoded, f'{key} attribution/transform mismatch'
        heatmaps.append(encoded)
    assert len(set(heatmaps)) == 3, 'Validation fixture unexpectedly repeats a model heatmap'
    for reference in result['reference_models'].values():
        assert set(reference['probabilities']) == set(result['class_names'])
        assert abs(sum(reference['probabilities'].values()) - 1) < 0.00001
        assert reference['visualizations']['overlay_b64'].startswith('data:image/jpeg;base64,')
    assert result['agreement']['consensus_class'] == result['models']['selected']['predicted_class']
    response = api.download_pdf_report(result["run_id"])
    assert Path(response.path).is_file()
    print(f"api_smoke_passed run_id={result['run_id']} report_bytes={Path(response.path).stat().st_size}")


if __name__ == "__main__":
    main()
