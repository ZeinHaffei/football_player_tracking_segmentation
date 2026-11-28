import cv2
import numpy as np

def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

class SAMSegmenter:
    def __init__(self, weights, device):
        from ultralytics import SAM
        self.model = SAM(weights)
        self.device = device

    def segment(self, frame, box):
        results = self.model(frame, bboxes=list(box), device=self.device, verbose=False)
        if not results or results[0].masks is None:
            return None
        masks = results[0].masks.data.cpu().numpy()
        if not masks.size:
            return None
        masks = masks > 0.5
        best = masks[np.argmax(masks.reshape(len(masks), -1).sum(axis=1))]
        mask = cv2.resize(best.astype(np.uint8)*255, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = clean_mask(mask)
        return mask if mask.any() else None
