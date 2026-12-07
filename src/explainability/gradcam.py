import torch
import torch.nn.functional as functional


class GradCAM:
    """Hook-safe Layer-4 Grad-CAM that leaves zero dangling hooks between requests."""

    def __init__(self, model, target_layer):
        self.model = model
        if isinstance(target_layer, str):
            target_layer = getattr(model, "model", model).get_submodule(target_layer)
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

    @torch.enable_grad()
    def generate(self, image, target_class=None):
        self.activations = None
        self.gradients = None
        activations = []
        hook = self.target_layer.register_forward_hook(
            lambda module, inputs, output: activations.append(output)
        )
        try:
            logits = self.model(image)
            if target_class is None:
                target_class = logits.argmax(dim=1).item()
            features = activations[0]
            gradient, = torch.autograd.grad(logits[:, target_class].sum(), features)
            self.activations = features.detach()
            self.gradients = gradient.detach()
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * features).sum(dim=1, keepdim=True).relu()
            cam = functional.interpolate(
                cam, size=image.shape[2:], mode="bilinear", align_corners=False
            ).squeeze()
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            return cam.detach().cpu().numpy(), logits.detach()
        finally:
            hook.remove()
