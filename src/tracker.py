import cv2

def clamp_bbox(box, width, height):
    x, y, w, h = map(int, box)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x+w), min(height, y+h)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

class PlayerTracker:
    def __init__(self, kind):
        name = {'csrt': 'TrackerCSRT_create', 'kcf': 'TrackerKCF_create'}[kind]
        factory = getattr(cv2, name, None) or getattr(getattr(cv2, 'legacy', None), name, None)
        if factory is None:
            raise RuntimeError('Tracker unavailable: install opencv-contrib-python')
        self.tracker = factory()

    def initialize(self, frame, roi):
        result = self.tracker.init(frame, tuple(map(int, roi)))
        if result is False:
            raise RuntimeError('Tracker initialization failed')

    def update(self, frame):
        ok, box = self.tracker.update(frame)
        return clamp_bbox(box, frame.shape[1], frame.shape[0]) if ok else None
