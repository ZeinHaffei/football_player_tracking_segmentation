import cv2
import numpy as np

def silhouette(frame, mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    edge = cv2.subtract(cv2.dilate(mask, kernel), mask)
    glow = cv2.GaussianBlur(edge, (0, 0), 8)
    color = np.array([255, 0, 255], dtype=np.float32)
    out = frame.astype(np.float32)
    for layer, strength in ((glow, .8), (mask, .9)):
        alpha = layer.astype(np.float32)[..., None] / 255 * strength
        out = out*(1-alpha) + color*alpha
    return np.clip(out, 0, 255).astype(np.uint8)

def render(frame, box, mask, points):
    out = silhouette(frame, mask) if mask is not None else frame.copy()
    for a, b in zip(points, list(points)[1:]):
        if a is not None and b is not None:
            cv2.line(out, a, b, (255,255,0), 2, cv2.LINE_AA)
    if box is not None:
        x1,y1,x2,y2 = box
        if mask is None:
            cv2.rectangle(out, (x1,y1), (x2-1,y2-1), (0,255,0), 2)
        cv2.putText(out, 'PLAYER 01', (x1,max(15,y1-8)), cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
    else:
        cv2.putText(out, 'TRACK LOST', (15,30), cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
    return out
