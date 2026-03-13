from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import importlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, NotRequired, Optional, Sequence, Tuple, TypedDict, cast

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

logger = logging.getLogger(__name__)

AVATAR_CANVAS_SIZE: Tuple[int, int] = (1024, 1024)


class LayerSpec(TypedDict):
    name: str
    prompt_type: str
    from_landmarks: str
    optional: NotRequired[bool]


LAYER_SPECS: List[LayerSpec] = [
    {"name": "body", "prompt_type": "box", "from_landmarks": "full_body"},
    {"name": "head", "prompt_type": "box", "from_landmarks": "face"},
    {"name": "hair_front", "prompt_type": "box", "from_landmarks": "hair_estimate"},
    {"name": "eyes_open", "prompt_type": "box", "from_landmarks": "eyes"},
    {"name": "mouth_closed", "prompt_type": "box", "from_landmarks": "mouth"},
    {"name": "blush_optional", "prompt_type": "box", "from_landmarks": "cheeks", "optional": True},
]

LEFT_EYE_INDICES: Sequence[int] = (33, 133, 159, 145, 160, 144, 158, 153)
RIGHT_EYE_INDICES: Sequence[int] = (362, 263, 386, 374, 387, 373, 385, 380)
MOUTH_OUTER_INDICES: Sequence[int] = (61, 291, 0, 17, 13, 14, 78, 308, 82, 312)
MOUTH_INNER_INDICES: Sequence[int] = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324)
NOSE_BRIDGE_INDICES: Sequence[int] = (6, 197, 195, 5, 4)
CHEEK_INDICES: Sequence[int] = (123, 352, 50, 280)


@dataclass(frozen=True)
class AvatarCreationResult:
    model_name: str
    model_dir: Path
    layer_paths: Dict[str, Path]


def create_avatar(
    image_path: Path,
    avatar_name: str,
    avatars_root: Path,
    sam_model_id: str = "facebook/sam-vit-huge",
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> AvatarCreationResult:
    emit_progress(progress_callback, 5, "Loading and preprocessing image")
    base_rgba = preprocess_image(image_path)

    emit_progress(progress_callback, 20, "Detecting face landmarks")
    landmarks = extract_landmark_regions(base_rgba)

    emit_progress(progress_callback, 35, "Segmenting image layers with SAM")
    masks = segment_avatar_image(
        image_path=image_path,
        sam_model_id=sam_model_id,
        device=device,
        preprocessed_image=base_rgba,
        landmarks=landmarks,
    )

    emit_progress(progress_callback, 65, "Generating expression variants")
    variants = generate_variants(base_rgba, masks, landmarks)

    model_dir = avatars_root / sanitize_avatar_name(avatar_name)
    layers_dir = model_dir / "layers"

    emit_progress(progress_callback, 80, "Saving transparent PNG layers")
    layer_paths = create_avatar_folder(masks, variants, base_rgba, layers_dir)

    emit_progress(progress_callback, 90, "Writing model metadata")
    write_model_files(model_dir, layer_paths)

    emit_progress(progress_callback, 100, "Avatar creation complete")
    return AvatarCreationResult(model_name=model_dir.name, model_dir=model_dir, layer_paths=layer_paths)


def segment_avatar_image(
    image_path: Path,
    sam_model_id: str = "facebook/sam-vit-huge",
    device: Optional[str] = None,
    preprocessed_image: Optional[np.ndarray] = None,
    landmarks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    if preprocessed_image is None:
        preprocessed_image = preprocess_image(image_path)
    if landmarks is None:
        landmarks = extract_landmark_regions(preprocessed_image)

    selected_device = resolve_device(device)
    logger.info("Running SAM segmentation on device: %s", selected_device)

    from transformers.models.sam.modeling_sam import SamModel
    from transformers.models.sam.processing_sam import SamProcessor

    processor = cast(Any, SamProcessor.from_pretrained(sam_model_id))
    model = cast(Any, SamModel.from_pretrained(sam_model_id))
    model.to(torch.device(selected_device))
    model.eval()

    image_rgb = cv2.cvtColor(preprocessed_image, cv2.COLOR_RGBA2RGB)
    image_pil = Image.fromarray(image_rgb)

    masks: Dict[str, np.ndarray] = {}
    fallback_body = build_bbox_mask(tuple(int(v) for v in landmarks["full_body"]), preprocessed_image.shape[:2])

    for spec in LAYER_SPECS:
        layer_name = spec["name"]
        bbox = landmarks.get(spec["from_landmarks"], landmarks["full_body"])
        if bbox is None and spec.get("optional", False):
            continue

        bbox_tuple = tuple(int(v) for v in bbox)
        prompt_box = ensure_valid_bbox(bbox_tuple, preprocessed_image.shape[:2])
        if prompt_box is None:
            if spec.get("optional", False):
                continue
            masks[layer_name] = fallback_body.copy()
            continue

        try:
            mask = run_sam_box_prompt(cast(Any, processor), model, image_pil, prompt_box, selected_device)
        except Exception as sam_error:
            logger.warning("SAM prompt failed for %s: %s", layer_name, sam_error)
            mask = build_bbox_mask(prompt_box, preprocessed_image.shape[:2])

        mask = clean_binary_mask(mask)
        if np.count_nonzero(mask) == 0 and not spec.get("optional", False):
            mask = build_bbox_mask(prompt_box, preprocessed_image.shape[:2])

        masks[layer_name] = mask

    if "body" not in masks:
        masks["body"] = fallback_body

    return masks


def generate_variants(
    base_img: np.ndarray,
    masks: Dict[str, np.ndarray],
    landmarks: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    variants: Dict[str, np.ndarray] = {}

    eye_mask = masks.get("eyes_open")
    left_eye_contour = landmarks.get("left_eye_contour")
    right_eye_contour = landmarks.get("right_eye_contour")
    if eye_mask is not None and left_eye_contour is not None and right_eye_contour is not None:
        skin_color = sample_skin_color(base_img, landmarks.get("nose_bridge"))
        eye_closed_rgba = base_img.copy()
        fill_color = (int(skin_color[0]), int(skin_color[1]), int(skin_color[2]), 255)
        cv2.fillPoly(eye_closed_rgba, [left_eye_contour], fill_color)
        cv2.fillPoly(eye_closed_rgba, [right_eye_contour], fill_color)
        variants["eyes_closed"] = apply_mask(eye_closed_rgba, eye_mask)

    mouth_mask = masks.get("mouth_closed")
    mouth_inner_contour = landmarks.get("mouth_inner_contour")
    if mouth_mask is not None and mouth_inner_contour is not None:
        mouth_open_rgba = base_img.copy()
        dilated = cv2.dilate(
            contour_to_mask(mouth_inner_contour, base_img.shape[:2]),
            np.ones((15, 15), dtype=np.uint8),
            iterations=1,
        )
        inpaint_mask = np.where((mouth_mask > 0) & (dilated == 0), 255, 0).astype(np.uint8)
        rgb = cv2.cvtColor(mouth_open_rgba, cv2.COLOR_RGBA2RGB)
        inpainted_rgb = cv2.inpaint(rgb, inpaint_mask, 3, cv2.INPAINT_NS)
        mouth_open_rgba[:, :, :3] = inpainted_rgb
        variants["mouth_open"] = apply_mask(mouth_open_rgba, mouth_mask)

    return variants


def create_avatar_folder(
    masks: Dict[str, np.ndarray],
    variants: Dict[str, np.ndarray],
    base_img: np.ndarray,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for name, mask in masks.items():
        layer_image = apply_mask(base_img, mask)
        output_path = output_dir / f"{name}.png"
        Image.fromarray(layer_image).save(output_path, "PNG")
        paths[name] = output_path

    for name, variant_image in variants.items():
        output_path = output_dir / f"{name}.png"
        Image.fromarray(variant_image).save(output_path, "PNG")
        paths[name] = output_path

    return paths


def write_model_files(model_dir: Path, layer_paths: Dict[str, Path]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    layers_dir = model_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    route_prefix = Path("Models") / "Avatars" / model_dir.name / "layers"

    entries: List[Dict[str, object]] = []
    z_order = ["body", "head", "hair_front", "eyes_open", "eyes_closed", "mouth_closed", "mouth_open", "blush_optional"]

    for pos_z, layer_name in enumerate(z_order):
        layer_path = layer_paths.get(layer_name)
        if layer_path is None:
            continue
        entry: Dict[str, object] = {
            "route": str((route_prefix / layer_path.name).as_posix()),
            "sizeX": AVATAR_CANVAS_SIZE[0],
            "sizeY": AVATAR_CANVAS_SIZE[1],
            "posX": 0,
            "posY": 0,
            "posZ": pos_z,
            "css": "",
            "use_css": False,
            "hotkeys": [],
            "animation": [],
            "rotation": 0,
            "blinking": "ignore",
            "talking": ["ignore"],
        }
        if layer_name == "eyes_open":
            entry["blinking"] = "blinking_open"
        elif layer_name == "eyes_closed":
            entry["blinking"] = "blinking_closed"
        elif layer_name == "mouth_closed":
            entry["talking"] = ["talking_closed"]
        elif layer_name == "mouth_open":
            entry["talking"] = ["talking_open", "talking_screaming"]

        entries.append(entry)

    model_json_path = model_dir / "model.json"
    model_json_path.write_text(json.dumps(entries, indent=4, ensure_ascii=False), encoding="utf-8")

    data_payload = {
        "shortcuts": [],
        "animations": {
            "idle": {"name": "None", "speed": 6.0, "iteration": 0, "easing": "ease-in-out", "direction": "normal"},
            "talking": {"name": "None", "speed": 0.5, "iteration": 0, "easing": "ease-in-out", "direction": "normal"},
            "screaming": {"name": "None", "speed": 0.5, "iteration": 0, "pacing": "ease-in-out", "direction": "normal"},
        },
    }
    (model_dir / "data.json").write_text(json.dumps(data_payload, indent=4, ensure_ascii=False), encoding="utf-8")

    thumb = compose_thumbnail(layer_paths)
    thumb.save(model_dir / "thumb.png", "PNG")
    (model_dir / "ai_generated.txt").write_text("ai-generated-avatar\n", encoding="utf-8")


def preprocess_image(image_path: Path) -> np.ndarray:
    image_bytes = image_path.read_bytes()
    remove_func = resolve_rembg_remove()
    removed = remove_func(image_bytes)

    if isinstance(removed, bytes):
        pil = Image.open(BytesIO(removed)).convert("RGBA")
    elif isinstance(removed, Image.Image):
        pil = removed.convert("RGBA")
    else:
        pil = Image.fromarray(np.asarray(removed)).convert("RGBA")

    rgba = np.array(pil)
    return center_and_resize(rgba, AVATAR_CANVAS_SIZE)


def extract_landmark_regions(rgba_img: np.ndarray) -> Dict[str, np.ndarray]:
    rgb = cv2.cvtColor(rgba_img, cv2.COLOR_RGBA2RGB)
    solutions = cast(Any, getattr(mp, "solutions"))
    mesh = solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    results = mesh.process(rgb)
    mesh.close()

    height, width = rgba_img.shape[:2]
    body_bbox = alpha_bbox(rgba_img)

    if not results.multi_face_landmarks:
        raise ValueError("No face detected in uploaded image")

    points = results.multi_face_landmarks[0].landmark
    all_face = np.array([[int(p.x * width), int(p.y * height)] for p in points], dtype=np.int32)

    face_bbox = contour_bbox(all_face, width, height)
    eyes_points = np.concatenate([
        gather_points(points, LEFT_EYE_INDICES, width, height),
        gather_points(points, RIGHT_EYE_INDICES, width, height),
    ])
    mouth_points = gather_points(points, MOUTH_OUTER_INDICES, width, height)

    eyes_bbox = contour_bbox(eyes_points, width, height, padding=18)
    mouth_bbox = contour_bbox(mouth_points, width, height, padding=20)

    x1, y1, x2, y2 = face_bbox
    hair_bbox = ensure_valid_bbox((x1, max(0, y1 - int((y2 - y1) * 0.5)), x2, y2), (height, width))

    cheeks = gather_points(points, CHEEK_INDICES, width, height)
    cheeks_bbox = contour_bbox(cheeks, width, height, padding=20)

    return {
        "full_body": np.array(body_bbox, dtype=np.int32),
        "face": np.array(face_bbox, dtype=np.int32),
        "hair_estimate": np.array(hair_bbox, dtype=np.int32),
        "eyes": np.array(eyes_bbox, dtype=np.int32),
        "mouth": np.array(mouth_bbox, dtype=np.int32),
        "cheeks": np.array(cheeks_bbox, dtype=np.int32),
        "left_eye_contour": gather_points(points, LEFT_EYE_INDICES, width, height),
        "right_eye_contour": gather_points(points, RIGHT_EYE_INDICES, width, height),
        "mouth_inner_contour": gather_points(points, MOUTH_INNER_INDICES, width, height),
        "nose_bridge": gather_points(points, NOSE_BRIDGE_INDICES, width, height),
    }


def run_sam_box_prompt(
    processor: Any,
    model: Any,
    image: Image.Image,
    bbox: Sequence[int],
    device: str,
) -> np.ndarray:
    normalized_box = [int(v) for v in bbox]
    inputs = processor(
        images=image,
        input_boxes=[[[normalized_box[0], normalized_box[1], normalized_box[2], normalized_box[3]]]],
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    original_sizes = cast(torch.Tensor, inputs["original_sizes"])
    reshaped_input_sizes = cast(torch.Tensor, inputs["reshaped_input_sizes"])
    image_processor = cast(Any, processor).image_processor
    masks = image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        original_sizes.cpu(),
        reshaped_input_sizes.cpu(),
    )
    scores = outputs.iou_scores.detach().cpu().numpy()
    best_idx = int(np.argmax(scores[0]))

    best_mask = masks[0][0][best_idx].numpy()
    return (best_mask > 0).astype(np.uint8)


def center_and_resize(image_rgba: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = target_size
    src_h, src_w = image_rgba.shape[:2]
    if src_h == 0 or src_w == 0:
        raise ValueError("Source image has invalid dimensions")

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    resized = cv2.resize(image_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 4), dtype=np.uint8)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas


def sample_skin_color(image_rgba: np.ndarray, contour: Optional[np.ndarray]) -> Tuple[int, int, int]:
    if contour is None or contour.size == 0:
        return 210, 180, 165

    sampled_pixels: List[np.ndarray] = []
    h, w = image_rgba.shape[:2]
    for point in contour:
        x, y = int(point[0]), int(point[1])
        if 0 <= x < w and 0 <= y < h:
            pixel = image_rgba[y, x]
            if pixel[3] > 0:
                sampled_pixels.append(pixel[:3])

    if not sampled_pixels:
        return 210, 180, 165

    median = np.median(np.array(sampled_pixels, dtype=np.uint8), axis=0).astype(np.uint8)
    return int(median[0]), int(median[1]), int(median[2])


def apply_mask(image_rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    clipped_mask = (mask > 0).astype(np.uint8)
    result = image_rgba.copy()
    result[:, :, 3] = result[:, :, 3] * clipped_mask
    result[:, :, :3] = result[:, :, :3] * clipped_mask[:, :, None]
    return result


def contour_to_mask(contour: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if contour.size == 0:
        return mask
    cv2.fillPoly(mask, [contour.astype(np.int32)], 1)
    return mask


def clean_binary_mask(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
    return cleaned


def gather_points(landmarks: Sequence[Any], indices: Sequence[int], width: int, height: int) -> np.ndarray:
    pts = [[int(cast(float, landmarks[i].x) * width), int(cast(float, landmarks[i].y) * height)] for i in indices]
    return np.array(pts, dtype=np.int32)


def contour_bbox(contour: np.ndarray, width: int, height: int, padding: int = 0) -> Tuple[int, int, int, int]:
    if contour.size == 0:
        return 0, 0, width, height
    x, y, w, h = cv2.boundingRect(contour.astype(np.int32))
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    return x1, y1, x2, y2


def alpha_bbox(image_rgba: np.ndarray) -> Tuple[int, int, int, int]:
    alpha = image_rgba[:, :, 3]
    coords = cv2.findNonZero((alpha > 0).astype(np.uint8))
    h, w = image_rgba.shape[:2]
    if coords is None:
        return 0, 0, w, h
    x, y, width, height = cv2.boundingRect(coords)
    return x, y, x + width, y + height


def build_bbox_mask(bbox: Sequence[int], shape: Tuple[int, int]) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mask = np.zeros(shape, dtype=np.uint8)
    mask[max(0, y1):min(shape[0], y2), max(0, x1):min(shape[1], x2)] = 1
    return mask


def ensure_valid_bbox(bbox: Sequence[int], shape: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = shape
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def resolve_device(device: Optional[str]) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_rembg_remove() -> Callable[..., Any]:
    try:
        rembg_module = importlib.import_module("rembg")
    except ImportError as exc:
        raise RuntimeError("rembg is not installed. Install dependencies before creating AI avatars.") from exc

    remove_func = getattr(rembg_module, "remove", None)
    if remove_func is None:
        raise RuntimeError("rembg.remove is unavailable in this environment.")
    return cast(Callable[..., Any], remove_func)


def compose_thumbnail(layer_paths: Dict[str, Path]) -> Image.Image:
    layer_order = ["body", "head", "hair_front", "eyes_open", "mouth_closed", "blush_optional"]
    composed = Image.new("RGBA", AVATAR_CANVAS_SIZE, (0, 0, 0, 0))
    for name in layer_order:
        layer_path = layer_paths.get(name)
        if layer_path is None or not layer_path.exists():
            continue
        layer = Image.open(layer_path).convert("RGBA")
        composed.alpha_composite(layer)
    return composed


def sanitize_avatar_name(name: str) -> str:
    clean = "".join(ch for ch in name.strip() if ch.isalnum() or ch in ("_", "-", " "))
    clean = clean.replace(" ", "_")
    if not clean:
        raise ValueError("Avatar name cannot be empty")
    return clean


def emit_progress(
    callback: Optional[Callable[[int, str], None]],
    percent: int,
    message: str,
) -> None:
    if callback is not None:
        callback(percent, message)
