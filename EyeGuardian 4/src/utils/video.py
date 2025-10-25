
from __future__ import annotations
import os, time, tempfile, numpy as np, cv2

def frames(camera_index:int=0, width:int=640, height:int=480, demo:bool=False):
    if demo:
        t=0
        while True:
            img=np.zeros((height,width,3),dtype=np.uint8)
            img[...,1]=(np.linspace(0,255,width,dtype=np.uint8)[None,:]+t)%255
            img[...,2]=(np.linspace(0,255,height,dtype=np.uint8)[:,None]+t)%255
            yield img; t=(t+2)%255; time.sleep(1/20.0)
    cap=cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open camera index {camera_index}")
    while True:
        ok,frame=cap.read()
        if not ok: break
        yield frame
    cap.release()

def frames_from_video(path:str, target_width:int=None, target_height:int=None):
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video file: {path}")
    while True:
        ok,frame=cap.read()
        if not ok: break
        if target_width and target_height:
            frame=cv2.resize(frame,(target_width,target_height))
        yield frame
    cap.release()
