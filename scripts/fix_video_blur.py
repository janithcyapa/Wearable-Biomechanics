"""Dual-detector (YOLO-Pose + YuNet) + temporal-tracking face/head anonymizer with QA contact sheets."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_YUNET_PATH = Path(
    "/home/jazz/.gemini/antigravity/brain/dc793596-1e4b-43db-952f-98f53c794bff/scratch/models/face_detection_yunet_2023mar.onnx"
)
DEFAULT_POSE_WEIGHTS = Path(
    "/home/jazz/.gemini/antigravity/brain/dc793596-1e4b-43db-952f-98f53c794bff/scratch/models/yolo11n-pose.pt"
)


class PureTorchPose:
    """Run yolo11n-pose.pt directly in pure PyTorch + NumPy NMS (no torchvision dependency)."""

    def __init__(self, weights_path: Path, imgsz: int = 640, conf: float = 0.15, iou: float = 0.50):
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        self.net = ckpt["model"].float().eval()
        self.net.model[-1].export = True
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        inp = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))[None])

        with torch.inference_mode():
            out = self.net(inp)
            if isinstance(out, (list, tuple)):
                out = out[0]
            pred = out[0].numpy().T  # (8400, 56)

        scores = pred[:, 4]
        keep = scores >= self.conf
        if not np.any(keep):
            return np.empty((0, 4), np.float32), np.empty((0, 17, 2), np.float32), np.empty((0, 17), np.float32)

        pred = pred[keep]
        scores = scores[keep]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = (cx - 0.5 * bw - pad_x) / scale
        y1 = (cy - 0.5 * bh - pad_y) / scale
        x2 = (cx + 0.5 * bw - pad_x) / scale
        y2 = (cy + 0.5 * bh - pad_y) / scale
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        # Pure-NumPy NMS
        order = np.argsort(-scores)
        kept = []
        while len(order) > 0:
            i = int(order[0])
            kept.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = max(1.0, (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
            area_r = np.maximum(1.0, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
            iou = inter / (area_i + area_r - inter)
            order = rest[iou <= self.iou]

        boxes = boxes[kept]
        kps_raw = pred[kept, 5:].reshape(-1, 17, 3)
        kps_xy = np.stack([(kps_raw[:, :, 0] - pad_x) / scale, (kps_raw[:, :, 1] - pad_y) / scale], axis=2).astype(np.float32)
        kps_cf = kps_raw[:, :, 2].astype(np.float32)
        return boxes, kps_xy, kps_cf


def _clip_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, w - 1))
    y1 = float(np.clip(y1, 0, h - 1))
    x2 = float(np.clip(x2, x1 + 4, w))
    y2 = float(np.clip(y2, y1 + 4, h))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _expand_box(box: np.ndarray, scale: float, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return _clip_box(np.array([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh]), w, h)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _merge_boxes(boxes: list[np.ndarray], iou_thresh: float = 0.40) -> list[np.ndarray]:
    if not boxes:
        return []
    merged: list[np.ndarray] = []
    for box in boxes:
        matched = False
        for i, mb in enumerate(merged):
            if _iou(box, mb) >= iou_thresh:
                merged[i] = np.array(
                    [min(mb[0], box[0]), min(mb[1], box[1]), max(mb[2], box[2]), max(mb[3], box[3])],
                    dtype=np.float32,
                )
                matched = True
                break
        if not matched:
            merged.append(box.copy())
    return merged


def _pose_head_boxes(p_boxes: np.ndarray, kps_xy: np.ndarray, kps_cf: np.ndarray, frame_w: int, frame_h: int) -> list[np.ndarray]:
    """Extract generous head bounding boxes for EVERY detected person from YOLO-pose."""
    boxes_out: list[np.ndarray] = []
    if len(p_boxes) == 0:
        return boxes_out

    for i, pb in enumerate(p_boxes):
        bx1, by1, bx2, by2 = pb
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        if bw < 18 or bh < 30:
            continue

        head_pts = []
        sh_pts = []
        if kps_xy is not None and kps_cf is not None and i < len(kps_xy):
            for idx in range(5):  # nose, eyes, ears
                if kps_cf[i, idx] >= 0.20 and (kps_xy[i, idx, 0] > 0 or kps_xy[i, idx, 1] > 0):
                    head_pts.append(kps_xy[i, idx])
            for idx in (5, 6):  # shoulders
                if kps_cf[i, idx] >= 0.20 and (kps_xy[i, idx, 0] > 0 or kps_xy[i, idx, 1] > 0):
                    sh_pts.append(kps_xy[i, idx])

        sh_dist = float(np.linalg.norm(sh_pts[0] - sh_pts[1])) if len(sh_pts) == 2 else 0.0

        if len(head_pts) >= 2:
            pts = np.asarray(head_pts, dtype=np.float32)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            span = float(max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
            size = max(2.3 * span, 0.58 * sh_dist, 0.26 * bw, 44.0)
        elif len(head_pts) == 1:
            cx, cy = float(head_pts[0][0]), float(head_pts[0][1])
            size = max(0.62 * sh_dist, 0.28 * bw, 48.0)
        elif len(sh_pts) == 2:
            sh_mid = 0.5 * (sh_pts[0] + sh_pts[1])
            cx = float(sh_mid[0])
            cy = float(sh_mid[1] - 0.42 * max(sh_dist, 0.22 * bw))
            size = max(0.65 * sh_dist, 0.30 * bw, 50.0)
        else:
            cx = float(bx1 + 0.5 * bw)
            cy = float(by1 + 0.14 * bh)
            size = max(0.32 * bw, 0.16 * bh, 46.0)

        size = min(size, 0.55 * max(bw, bh), 240.0)
        # Keep blur focused on head/face without spilling onto shoulders/arms
        half_w = 0.48 * size
        half_h = 0.55 * size
        box = _clip_box(np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h]), frame_w, frame_h)
        boxes_out.append(box)
    return boxes_out


def _yunet_face_boxes(detector, frame_bgr: np.ndarray, det_w: int, det_h: int) -> list[np.ndarray]:
    """Run YuNet on downscaled frame for small/distant background faces."""
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    _, faces = detector.detect(small)
    if faces is None or len(faces) == 0:
        return []
    sx, sy = w / float(det_w), h / float(det_h)
    out = []
    for f in faces:
        fx, fy, fw, fh = f[:4]
        box = np.array([fx * sx, fy * sy, (fx + fw) * sx, (fy + fh) * sy], dtype=np.float32)
        out.append(_expand_box(box, 1.35, w, h))
    return out


def _track_and_interpolate(
    detections_per_frame: list[list[np.ndarray]],
    frame_w: int,
    frame_h: int,
    max_gap: int = 24,
    edge_pad: int = 3,
    min_track_obs: int = 4,
) -> tuple[list[list[np.ndarray]], list[bool]]:
    """Link detections into tracks, bridge gaps via linear interpolation, and buffer track ends."""
    n_frames = len(detections_per_frame)
    # tracks: list of dicts {frame_idx: box}
    tracks: list[dict[int, np.ndarray]] = []
    track_last_frame: list[int] = []

    for f_idx, dets in enumerate(detections_per_frame):
        used_tracks: set[int] = set()
        for box in dets:
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            bsize = max(box[2] - box[0], box[3] - box[1], 40.0)
            best_t = -1
            best_score = -1.0
            for t_id, last_f in enumerate(track_last_frame):
                if t_id in used_tracks or (f_idx - last_f) > max_gap:
                    continue
                prev = tracks[t_id][last_f]
                pcx, pcy = 0.5 * (prev[0] + prev[2]), 0.5 * (prev[1] + prev[3])
                dist = float(np.hypot(cx - pcx, cy - pcy))
                max_dist = (1.6 + 0.12 * (f_idx - last_f)) * max(bsize, prev[2] - prev[0], prev[3] - prev[1])
                ov = _iou(box, prev)
                if ov > 0.10 or dist <= max_dist:
                    score = ov * 2.0 + max(0.0, 1.0 - dist / max(max_dist, 1.0))
                    if score > best_score:
                        best_score = score
                        best_t = t_id
            if best_t >= 0:
                tracks[best_t][f_idx] = box
                track_last_frame[best_t] = f_idx
                used_tracks.add(best_t)
            else:
                tracks.append({f_idx: box})
                track_last_frame.append(f_idx)
                used_tracks.add(len(tracks) - 1)

    final_boxes: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
    interp_flag: list[bool] = [False] * n_frames

    for tr in tracks:
        obs = sorted(tr.keys())
        # Filter out brief false-positive flickers (e.g., arms/elbows/plates)
        if len(obs) < min_track_obs:
            continue
        # Keep observed frames
        for f_idx in obs:
            final_boxes[f_idx].append(tr[f_idx])

        # Interpolate internal gaps <= max_gap
        for k in range(len(obs) - 1):
            f0, f1 = obs[k], obs[k + 1]
            gap = f1 - f0
            if 1 < gap <= max_gap:
                b0, b1 = tr[f0], tr[f1]
                for ft in range(f0 + 1, f1):
                    alpha = (ft - f0) / float(gap)
                    interp_box = (1.0 - alpha) * b0 + alpha * b1
                    final_boxes[ft].append(_expand_box(interp_box, 1.15, frame_w, frame_h))
                    interp_flag[ft] = True

        # Buffer entry/exit by edge_pad frames (only for tracks lasting >= 2 frames)
        if len(obs) >= 2:
            f_start, f_end = obs[0], obs[-1]
            for ft in range(max(0, f_start - edge_pad), f_start):
                final_boxes[ft].append(_expand_box(tr[f_start], 1.10, frame_w, frame_h))
            for ft in range(f_end + 1, min(n_frames, f_end + edge_pad + 1)):
                final_boxes[ft].append(_expand_box(tr[f_end], 1.10, frame_w, frame_h))

    return final_boxes, interp_flag


def _apply_elliptical_blur(frame: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
    h, w = frame.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        rw, rh = x2 - x1, y2 - y1
        if rw < 6 or rh < 6:
            continue
        roi = frame[y1:y2, x1:x2]
        k = max(31, int(0.65 * min(rw, rh))) | 1
        k = min(k, 151)
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        blurred = cv2.GaussianBlur(blurred, (k, k), 0)

        mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 1.0, -1)
        feather = max(5, int(0.15 * min(rw, rh))) | 1
        mask = cv2.GaussianBlur(mask, (feather, feather), 0)[..., None]
        frame[y1:y2, x1:x2] = (blurred * mask + roi * (1.0 - mask)).astype(np.uint8)
    return frame


def _save_qa_sheet(samples: list[tuple[int, float, np.ndarray, int, bool]], out_path: Path) -> None:
    if not samples:
        return
    cols, rows = 4, 4
    cell_w, cell_h = 270, 480
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
    for idx, (f_idx, t_s, img, n_heads, is_interp) in enumerate(samples[: rows * cols]):
        r, c = divmod(idx, cols)
        thumb = cv2.resize(img, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        tag = f"f={f_idx} ({t_s:.1f}s) | {n_heads}h" + (" [INT]" if is_interp else "")
        cv2.rectangle(thumb, (0, 0), (cell_w, 26), (0, 0, 0), -1)
        col = (0, 210, 255) if is_interp else (120, 255, 160)
        cv2.putText(thumb, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = thumb
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def process_video(
    in_path: Path,
    out_path: Path,
    qa_path: Path,
    pose_model: PureTorchPose,
    yunet_path: Path,
    overrides: list[dict] | None = None,
    stride: int = 2,
) -> dict:
    t0 = time.time()
    cap = cv2.VideoCapture(str(in_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    det_w, det_h = 540, int(round(540 * h / w))
    yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (det_w, det_h), 0.65, 0.30, 5000)

    # Pass 1: Detect all heads/faces (every `stride` frames; tracker smoothly interpolates intermediate frames)
    dets_per_frame: list[list[np.ndarray]] = []
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx % stride == 0:
            p_boxes_raw, kps_xy, kps_cf = pose_model.detect(frame)
            p_boxes = _pose_head_boxes(p_boxes_raw, kps_xy, kps_cf, w, h)
            y_boxes = _yunet_face_boxes(yunet, frame, det_w, det_h)
            dets_per_frame.append(_merge_boxes(p_boxes + y_boxes))
        else:
            dets_per_frame.append([])
        f_idx += 1
        if f_idx % 500 == 0:
            print(f"  [{in_path.name}] Pass 1 (detect, stride={stride}): {f_idx}/{n_frames_est} ({time.time() - t0:.1f}s)", flush=True)
    cap.release()
    n_frames = len(dets_per_frame)

    # Pass 2: Track & fill gaps + apply any manual overrides
    tracked_boxes, interp_flags = _track_and_interpolate(
        dets_per_frame, w, h, max_gap=max(24, stride * 12), edge_pad=max(3, stride + 1), min_track_obs=4
    )
    if overrides:
        for ov in overrides:
            f0 = max(0, int(round(ov.get("t_start", 0.0) * fps)))
            f1 = min(n_frames, int(round(ov.get("t_end", n_frames / fps) * fps)))
            ov_box = _clip_box(np.array(ov["box"], dtype=np.float32), w, h)
            for ft in range(f0, f1):
                tracked_boxes[ft].append(ov_box)

    # Pick 16 QA frames: mix of evenly spaced + interpolated + multi-head frames
    interp_idxs = [i for i, fl in enumerate(interp_flags) if fl]
    multi_idxs = [i for i, bs in enumerate(tracked_boxes) if len(bs) >= 2]
    qa_set: set[int] = set(np.linspace(0, max(0, n_frames - 1), 10, dtype=int).tolist())
    for pool, take in [(interp_idxs, 3), (multi_idxs, 3)]:
        if pool:
            picks = np.linspace(0, len(pool) - 1, min(take, len(pool)), dtype=int)
            qa_set.update(pool[p] for p in picks)
    while len(qa_set) < min(16, n_frames):
        qa_set.add(int((len(qa_set) * 97) % n_frames))
    qa_target = sorted(qa_set)[:16]
    qa_target_set = set(qa_target)
    qa_samples: list[tuple[int, float, np.ndarray, int, bool]] = []

    # Pass 3: Render blurred frames & encode via ffmpeg
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    cap = cv2.VideoCapture(str(in_path))
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        blurred = _apply_elliptical_blur(frame, tracked_boxes[i])
        proc.stdin.write(blurred.tobytes())
        if i in qa_target_set:
            qa_samples.append((i, i / fps, blurred.copy(), len(tracked_boxes[i]), interp_flags[i]))
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {in_path.name}")

    _save_qa_sheet(qa_samples, qa_path)
    elapsed = time.time() - t0
    stats = {
        "video": in_path.name,
        "frames": n_frames,
        "frames_with_blur": sum(1 for bs in tracked_boxes if len(bs) > 0),
        "frames_multi_person": len(multi_idxs),
        "frames_gap_filled": len(interp_idxs),
        "elapsed_s": round(elapsed, 1),
    }
    print(f"✅ {in_path.name}: {stats}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix dropped lifter blur and unblurred background faces.")
    parser.add_argument("--input-dir", default="Videos Need Fixing")
    parser.add_argument("--output-dir", default="Videos Fixed")
    parser.add_argument("--only", default="", help="Optional comma-separated video filenames to process.")
    parser.add_argument("--overrides", default="", help="Optional JSON path with manual override boxes.")
    parser.add_argument("--stride", type=int, default=2, help="Detect every N frames and interpolate in between.")
    parser.add_argument("--pose-conf", type=float, default=0.40, help="YOLO-pose person confidence threshold.")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    qa_dir = out_dir / "qa"

    overrides_map = json.loads(Path(args.overrides).read_text()) if args.overrides and Path(args.overrides).exists() else {}

    DEFAULT_POSE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    pose_model = PureTorchPose(DEFAULT_POSE_WEIGHTS, imgsz=640, conf=args.pose_conf, iou=0.50)

    videos = sorted(in_dir.glob("*.mp4"))
    if args.only.strip():
        keep = {s.strip() for s in args.only.split(",") if s.strip()}
        videos = [v for v in videos if v.name in keep]

    all_stats = []
    for vid in videos:
        st = process_video(
            in_path=vid,
            out_path=out_dir / vid.name,
            qa_path=qa_dir / f"{vid.stem}_qa.jpg",
            pose_model=pose_model,
            yunet_path=DEFAULT_YUNET_PATH,
            overrides=overrides_map.get(vid.name),
            stride=args.stride,
        )
        all_stats.append(st)

    (out_dir / "qa" / "summary.json").write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
    print("\n🎉 All videos processed! QA contact sheets saved to:", qa_dir)


if __name__ == "__main__":
    main()
