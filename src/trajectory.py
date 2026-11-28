from collections import deque

class Trajectory:
    def __init__(self, length=90):
        if length < 2:
            raise ValueError('History must be at least 2')
        self.points = deque(maxlen=length)

    def update(self, box):
        if box is None:
            self.points.append(None)
            return None
        x1, y1, x2, y2 = box
        point = ((x1+x2)//2, y2-1)
        self.points.append(point)
        return point
