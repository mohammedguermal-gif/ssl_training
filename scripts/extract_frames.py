import os
import argparse
import cv2
from tqdm import tqdm


def extract_frames(input_dir: str, output_dir: str, fps: int, crop_mode: str, size: int, num_workers: int = 4):
    os.makedirs(output_dir, exist_ok=True)
    video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    video_paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(video_exts):
                video_paths.append(os.path.join(root, f))

    for v in tqdm(video_paths, desc="Extracting frames"):
        rel = os.path.relpath(v, input_dir)
        stem = os.path.splitext(rel)[0]
        out_dir = os.path.join(output_dir, stem)
        os.makedirs(out_dir, exist_ok=True)

        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            continue

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or src_fps <= 0:
            interval = 1
        else:
            interval = max(int(round(src_fps / fps)), 1)

        idx = 0
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval == 0:
                h, w = frame.shape[:2]
                if crop_mode == "clip_center":
                    scale = float(size) / float(min(h, w))
                    nh, nw = int(round(h * scale)), int(round(w * scale))
                    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
                    y0 = max((nh - size) // 2, 0)
                    x0 = max((nw - size) // 2, 0)
                    img = img[y0:y0 + size, x0:x0 + size]
                    if img.shape[0] != size or img.shape[1] != size:
                        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
                else:
                    img = cv2.resize(frame, (size, size), interpolation=cv2.INTER_CUBIC)
                out_path = os.path.join(out_dir, f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(out_path, img)
                frame_id += 1
            idx += 1
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--fps", type=int, default=2)
    ap.add_argument("--crop_mode", type=str, default="clip_center")
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()
    extract_frames(args.input_dir, args.output_dir, args.fps, args.crop_mode, args.size, args.num_workers)


if __name__ == "__main__":
    main()






