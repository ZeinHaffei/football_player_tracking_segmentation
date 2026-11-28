import numpy as np
from src.tracker import clamp_bbox
from src.trajectory import Trajectory
from src.segmenter import clean_mask
from src.visualization import render

def test_clamp():
    assert clamp_bbox((-2,3,10,20),10,10)==(0,3,8,10)
    assert clamp_bbox((20,20,2,2),10,10) is None

def test_history():
    t=Trajectory(2)
    assert t.update((0,0,10,20))==(5,19)
    t.update(None)
    t.update((2,2,12,22))
    assert list(t.points)==[None,(7,21)]

def test_mask():
    m=np.zeros((40,40),np.uint8); m[10:30,10:30]=255
    assert clean_mask(m).shape==m.shape

def test_render():
    frame=np.zeros((40,40,3),np.uint8)
    mask=np.zeros((40,40),np.uint8); mask[10:30,10:30]=255
    out=render(frame,(10,10,30,30),mask,[(15,29),None,(20,29)])
    assert out.shape==frame.shape and out.any() and not frame.any()
