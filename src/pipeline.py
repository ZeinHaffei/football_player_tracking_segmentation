import csv
import json
import math
import time
import cv2
from .tracker import PlayerTracker, clamp_bbox
from .segmenter import SAMSegmenter
from .trajectory import Trajectory
from .visualization import render

class Pipeline:
    def __init__(self, config):
        self.config = config

    def run(self):
        c = self.config
        if c.input.resolve() == c.output.resolve():
            raise ValueError('Input and output must differ')
        c.output.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(c.input))
        writer = None
        try:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot read {c.input}')
            h,w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 25.0
            roi = c.roi if c.roi is not None else cv2.selectROI('Select player', frame, False, True)
            if c.roi is None:
                cv2.destroyWindow('Select player')
            box = clamp_bbox(roi,w,h)
            if box is None:
                raise ValueError('Invalid or cancelled ROI')
            x1,y1,x2,y2 = box
            tracker = PlayerTracker(c.tracker)
            tracker.initialize(frame,(x1,y1,x2-x1,y2-y1))
            segmenter = SAMSegmenter(c.weights,c.device)
            history = Trajectory(c.history)
            writer = cv2.VideoWriter(str(c.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not writer.isOpened():
                raise RuntimeError('Cannot open output video writer')
            count = tracked = segmented = 0
            start = time.perf_counter()
            with c.output.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
                rows = csv.writer(f)
                rows.writerow(['frame','time_s','x_px','y_px','tracked','segmented'])
                while ok:
                    if count:
                        box = tracker.update(frame)
                    mask = segmenter.segment(frame,box) if box is not None else None
                    point = history.update(box)
                    tracked += int(box is not None)
                    segmented += int(mask is not None)
                    rows.writerow([count,count/fps,*(point or ('','')),int(box is not None),int(mask is not None)])
                    result = render(frame,box,mask,history.points)
                    writer.write(result)
                    count += 1
                    if c.show:
                        cv2.imshow('Player tracking',result)
                        if cv2.waitKey(1)&0xff == ord('q'):
                            break
                    ok,frame = cap.read()
            elapsed = time.perf_counter()-start
            metrics = {'frames':count,'tracked_frames':tracked,'segmented_frames':segmented,'processing_fps':count/max(elapsed,1e-9),'elapsed_s':elapsed,'source_fps':fps}
            c.output.with_suffix('.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            return metrics
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if c.show or c.roi is None:
                cv2.destroyAllWindows()
