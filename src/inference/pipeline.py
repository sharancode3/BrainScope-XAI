"""Validation-selected image classifier and its per-analysis artifacts."""

import base64
import json
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

from src.explainability.gradcam import GradCAM
from src.inference.input_pipeline import CLASS_NAMES, decode_grayscale, raw_image_to_tensor
from src.models.resnet import create_model

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(os.getenv('BRAINX_RUNS_DIR', ROOT / 'results/app_runs')).resolve()
selection = json.loads((ROOT / 'results/continuation/raw_rot5_imbalance/selection.json').read_text())
manifest = json.loads((ROOT / 'results/experiments/raw_rot5_seed17/run_manifest.json').read_text())
CHECKPOINT_CONFIGS = {'selected': {
    'name': 'Raw + ±5° ResNet-18 (seed 17)', 'checkpoint': selection['selected_checkpoint'],
    'preprocessing': 'Raw grayscale', 'imbalance_strategy': selection['selected_strategy'],
    'validation_accuracy': manifest['best_val_accuracy'], 'validation_macro_f1': manifest['best_val_macro_f1'],
    'validation_balanced_accuracy': manifest['best_val_balanced_accuracy'],
}}
REFERENCE_NAMES = {'he': 'Global HE ResNet-18', 'clahe': 'CLAHE ResNet-18'}


def encode_image(image):
    success, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise OSError('Could not encode analysis image')
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('ascii')


class MRIAnalysisEngine:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = create_model(num_classes=4, pretrained=False)
        model.load_state_dict(torch.load(ROOT / selection['selected_checkpoint'], map_location='cpu', weights_only=True))
        self.models = {'selected': model.to(self.device).eval()}
        backbone = getattr(model, 'model', model)
        self.gradcams = {'selected': GradCAM(model, backbone.layer4[-1])}
        self.reference_cams = {}
        self.reference_errors = {}
        for key in REFERENCE_NAMES:
            try:
                reference = create_model(num_classes=4, pretrained=False)
                reference.load_state_dict(torch.load(ROOT / f'checkpoints/resnet18_{key}.pth', map_location='cpu', weights_only=True))
                self.reference_cams[key] = GradCAM(reference.eval(), reference.layer4[-1])
            except Exception as exc:
                logging.exception('Could not load %s reference', key)
                self.reference_errors[key] = f'{key.upper()} checkpoint could not be loaded ({type(exc).__name__}).'
        self.lock = threading.Lock()

    def _reference_results(self, gray):
        results = {}
        for key in REFERENCE_NAMES:
            results[key] = {'name': REFERENCE_NAMES[key], 'checkpoint': f'checkpoints/resnet18_{key}.pth',
                            'preprocessing': 'Global histogram equalization' if key == 'he' else 'CLAHE: clip 2.0, 8x8 tiles'}
            if key in self.reference_errors:
                results[key]['error'] = self.reference_errors[key]
                continue
            try:
                filtered = cv2.equalizeHist(gray) if key == 'he' else cv2.createCLAHE(2.0, (8, 8)).apply(gray)
                tensor, rgb = raw_image_to_tensor(filtered)
                cam, logits = self.reference_cams[key].generate(tensor.unsqueeze(0))
                scores = logits.softmax(1)[0].tolist()
                index = int(np.argmax(scores))
                heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                results[key].update({'predicted_class': CLASS_NAMES[index], 'confidence_pct': round(scores[index] * 100, 2),
                            'score_type': 'uncalibrated_softmax', 'probabilities': dict(zip(CLASS_NAMES, scores)),
                            'visualizations': {'preprocessed_b64': encode_image(rgb),
                                               'heatmap_b64': encode_image(heat),
                                               'overlay_b64': encode_image(cv2.addWeighted(rgb, 0.6, heat, 0.4, 0))}})
            except Exception as exc:
                logging.exception('%s attribution failed', key)
                results[key]['error'] = f'{key.upper()} attribution failed ({type(exc).__name__}).'
        return results

    def analyze(self, image_bytes, filename='uploaded_mri.jpg'):
        gray = decode_grayscale(image_bytes)
        tensor, raw = raw_image_to_tensor(gray)
        with self.lock:
            cam, logits = self.gradcams['selected'].generate(tensor.unsqueeze(0).to(self.device))
            references = self._reference_results(gray)
        scores = logits.softmax(1)[0].tolist()
        index = int(np.argmax(scores))
        prediction = CLASS_NAMES[index]
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(raw, 0.6, heat, 0.4, 0)
        run_id = f'run_{int(time.time())}_{uuid.uuid4().hex[:12]}'
        directory = RUNS_DIR / run_id
        original = encode_image(raw)
        config = CHECKPOINT_CONFIGS['selected']
        model = {**config, 'id': 'selected', 'predicted_index': index, 'predicted_class': prediction,
                 'confidence': scores[index], 'confidence_pct': round(scores[index] * 100, 2),
                 'score_type': 'uncalibrated_softmax', 'probabilities': dict(zip(CLASS_NAMES, scores)),
                 'benchmark_acc': f"{config['validation_accuracy']:.2%}",
                 'benchmark_macro_f1': f"{config['validation_macro_f1']:.2%}",
                 'visualizations': {'original_b64': original, 'preprocessed_b64': original,
                                    'heatmap_b64': encode_image(heat), 'overlay_b64': encode_image(overlay),
                                    'heatmap_file': str(directory / 'heatmap_selected.png'),
                                    'overlay_file': str(directory / 'overlay_selected.png')}}
        result = {'run_id': run_id, 'run_dir': str(directory), 'filename': Path(filename).name,
                  'timestamp': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), 'device': str(self.device),
                  'class_names': CLASS_NAMES, 'image_dimensions': f'{gray.shape[1]}x{gray.shape[0]}',
                  'models': {'selected': model}, 'reference_models': references, 'preprocessing': {'original': original},
                  'agreement': {'status': 'Selected model prediction', 'level': 'single', 'consensus_class': prediction,
                                'summary': 'One validation-selected model. Its uncalibrated softmax score is not a diagnosis.'}}
        directory.mkdir(parents=True)
        try:
            for name, image in [('original_raw', raw), ('prep_selected', raw), ('heatmap_selected', heat), ('overlay_selected', overlay)]:
                if not cv2.imwrite(str(directory / f'{name}.png'), image):
                    raise OSError(f'Could not save {name}')
            (directory / 'analysis.json').write_text(json.dumps(result), encoding='utf-8')
        except Exception:
            shutil.rmtree(directory)
            raise
        return result