import copy
import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from docling_core.types.doc import CoordOrigin, DocItemLabel
from PIL import Image

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import BoundingBox, Cluster, LayoutPrediction, Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.layout_model_specs import DOCLING_LAYOUT_V2, LayoutModelConfig
from docling.datamodel.pipeline_options import LayoutOptions
from docling.datamodel.settings import settings
from docling.models.base_layout_model import BaseLayoutModel
from docling.models.utils.hf_model_download import download_hf_model
from docling.utils.accelerator_utils import decide_device
from docling.utils.layout_postprocessor import LayoutPostprocessor
from docling.utils.profiling import TimeRecorder
from docling.utils.visualization import draw_clusters

_log = logging.getLogger(__name__)


class LayoutModel(BaseLayoutModel):
    TEXT_ELEM_LABELS = [
        DocItemLabel.TEXT,
        DocItemLabel.FOOTNOTE,
        DocItemLabel.CAPTION,
        DocItemLabel.CHECKBOX_UNSELECTED,
        DocItemLabel.CHECKBOX_SELECTED,
        DocItemLabel.SECTION_HEADER,
        DocItemLabel.PAGE_HEADER,
        DocItemLabel.PAGE_FOOTER,
        DocItemLabel.CODE,
        DocItemLabel.LIST_ITEM,
        DocItemLabel.FORMULA,
    ]
    PAGE_HEADER_LABELS = [DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER]

    TABLE_LABELS = [DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX]
    FIGURE_LABEL = DocItemLabel.PICTURE
    FORMULA_LABEL = DocItemLabel.FORMULA
    CONTAINER_LABELS = [DocItemLabel.FORM, DocItemLabel.KEY_VALUE_REGION]

    def __init__(
        self,
        artifacts_path: Optional[Path],
        accelerator_options: AcceleratorOptions,
        options: LayoutOptions,
        enable_remote_services: bool = False,
    ):
        from docling_ibm_models.layoutmodel.layout_predictor import LayoutPredictor

        _ = enable_remote_services
        self.options = options

        device = decide_device(accelerator_options.device)
        layout_model_config = options.model_spec
        model_repo_folder = layout_model_config.model_repo_folder
        model_path = layout_model_config.model_path

        if artifacts_path is None:
            artifacts_path = (
                self.download_models(layout_model_config=layout_model_config)
                / model_path
            )
        else:
            if (artifacts_path / model_repo_folder).exists():
                artifacts_path = artifacts_path / model_repo_folder / model_path
            elif (artifacts_path / model_path).exists():
                warnings.warn(
                    "The usage of artifacts_path containing directly "
                    f"{model_path} is deprecated. Please point "
                    "the artifacts_path to the parent containing "
                    f"the {model_repo_folder} folder.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                artifacts_path = artifacts_path / model_path

        self.layout_predictor = LayoutPredictor(
            artifact_path=str(artifacts_path),
            device=device,
            num_threads=accelerator_options.num_threads,
        )

    @classmethod
    def get_options_type(cls) -> type[LayoutOptions]:
        return LayoutOptions

    @staticmethod
    def download_models(
        local_dir: Optional[Path] = None,
        force: bool = False,
        progress: bool = False,
        layout_model_config: LayoutModelConfig = LayoutOptions().model_spec,  # use default
    ) -> Path:
        return download_hf_model(
            repo_id=layout_model_config.repo_id,
            revision=layout_model_config.revision,
            local_dir=local_dir,
            force=force,
            progress=progress,
        )

    def draw_clusters_and_cells_side_by_side(
        self, conv_res, page, clusters, mode_prefix: str, show: bool = False
    ):
        """
        Draws a page image side by side with clusters filtered into two categories:
        - Left: Clusters excluding FORM, KEY_VALUE_REGION, and PICTURE.
        - Right: Clusters including FORM, KEY_VALUE_REGION, and PICTURE.
        Includes label names and confidence scores for each cluster.
        """
        scale_x = page.image.width / page.size.width
        scale_y = page.image.height / page.size.height

        # Filter clusters for left and right images
        exclude_labels = {
            DocItemLabel.FORM,
            DocItemLabel.KEY_VALUE_REGION,
            DocItemLabel.PICTURE,
        }
        left_clusters = [c for c in clusters if c.label not in exclude_labels]
        right_clusters = [c for c in clusters if c.label in exclude_labels]
        # Create a deep copy of the original image for both sides
        left_image = page.image.copy()
        right_image = page.image.copy()

        # Draw clusters on both images
        draw_clusters(left_image, left_clusters, scale_x, scale_y)
        draw_clusters(right_image, right_clusters, scale_x, scale_y)
        # Combine the images side by side
        combined_width = left_image.width * 2
        combined_height = left_image.height
        combined_image = Image.new("RGB", (combined_width, combined_height))
        combined_image.paste(left_image, (0, 0))
        combined_image.paste(right_image, (left_image.width, 0))
        if show:
            combined_image.show()
        else:
            out_path: Path = (
                Path(settings.debug.debug_output_path)
                / f"debug_{conv_res.input.file.stem}"
            )
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / f"{mode_prefix}_layout_page_{page.page_no:05}.png"
            combined_image.save(str(out_file), format="png")

    def predict_layout(
        self,
        conv_res: ConversionResult,
        pages: Sequence[Page],
    ) -> Sequence[LayoutPrediction]:
        # Convert to list to ensure predictable iteration
        pages = list(pages)

        # Separate valid and invalid pages
        valid_pages = []
        valid_page_images: List[Union[Image.Image, np.ndarray]] = []

        for page in pages:
            assert page._backend is not None
            if not page._backend.is_valid():
                continue

            assert page.size is not None
            page_image = page.get_image(scale=1.0)
            assert page_image is not None

            valid_pages.append(page)
            valid_page_images.append(page_image)

        # Process all valid pages with batch prediction
        batch_predictions = []
        if valid_page_images:
            with TimeRecorder(conv_res, "layout"):
                batch_predictions = self.layout_predictor.predict_batch(  # type: ignore[attr-defined]
                    valid_page_images
                )

        # Process each page with its predictions
        layout_predictions: list[LayoutPrediction] = []
        valid_page_idx = 0
        for page in pages:
            assert page._backend is not None
            if not page._backend.is_valid():
                existing_prediction = page.predictions.layout or LayoutPrediction()
                page.predictions.layout = existing_prediction
                layout_predictions.append(existing_prediction)
                continue

            page_predictions = batch_predictions[valid_page_idx]
            valid_page_idx += 1

            clusters = []
            for ix, pred_item in enumerate(page_predictions):
                label = DocItemLabel(
                    pred_item["label"].lower().replace(" ", "_").replace("-", "_")
                )  # Temporary, until docling-ibm-model uses docling-core types
                cluster = Cluster(
                    id=ix,
                    label=label,
                    confidence=pred_item["confidence"],
                    bbox=BoundingBox.model_validate(pred_item),
                    cells=[],
                )
                clusters.append(cluster)

            if settings.debug.visualize_raw_layout:
                self.draw_clusters_and_cells_side_by_side(
                    conv_res, page, clusters, mode_prefix="raw"
                )

            # Apply postprocessing
            processed_clusters, processed_cells = LayoutPostprocessor(
                page, clusters, self.options
            ).postprocess()
            # Note: LayoutPostprocessor updates page.cells and page.parsed_page internally

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    "Mean of empty slice|invalid value encountered in scalar divide",
                    RuntimeWarning,
                    "numpy",
                )

                conv_res.confidence.pages[page.page_no].layout_score = float(
                    np.mean([c.confidence for c in processed_clusters])
                )

                conv_res.confidence.pages[page.page_no].ocr_score = float(
                    np.mean([c.confidence for c in processed_cells if c.from_ocr])
                )

            prediction = LayoutPrediction(clusters=processed_clusters)
            page.predictions.layout = prediction

            if settings.debug.visualize_layout:
                self.draw_clusters_and_cells_side_by_side(
                    conv_res, page, processed_clusters, mode_prefix="postprocessed"
                )

            layout_predictions.append(prediction)

        return layout_predictions


class YoloLayoutModel(BaseLayoutModel):
    """
    Layout model adapter supporting both YOLOv8 PyTorch (.pt) and ONNX (.onnx) formats.
    Automatically selects the best engine based on model extension and available hardware.
    """

    def __init__(
        self,
        artifacts_path: Optional[Path],
        accelerator_options: AcceleratorOptions,
        options: LayoutOptions,
    ):
        self.options = options

        device = decide_device(accelerator_options.device)
        layout_model_config = options.model_spec
        model_repo_folder = layout_model_config.model_repo_folder
        model_path = layout_model_config.model_path

        if artifacts_path is None:
            artifacts_path = (
                self.download_models(layout_model_config=layout_model_config)
                / model_path
            )

        self.img_size = 640

        # check onnx path exists
        artifacts_path = Path(artifacts_path)
        artifacts_onnx_path = artifacts_path.with_suffix(".onnx")
        _log.info(f"artifacts_onnx_path = {artifacts_onnx_path}")

        # export onnx
        if device == "cpu" and not artifacts_onnx_path.exists():
            try:
                from ultralytics import YOLO

                model = YOLO(str(artifacts_path))
                path = model.export(format="onnx", imgsz=self.img_size, opset=12)
                _log.info(f"Exporting YOLO model to ONNX path = {path}")
            except ImportError:
                _log.debug("ultralytics not installed, skipping on-the-fly ONNX export.")
            except Exception as e:
                _log.warning(f"Failed to export YOLO model to ONNX: {e}")

        # Choose Engine: Prefer ONNX if forced or on CPU, otherwise Torch
        if artifacts_onnx_path.exists() and (device == "cpu" or getattr(self.options, "force_onnx", False)):
            self.engine_type = "onnx"
            try:
                import onnxruntime as ort
            except ImportError:
                raise ImportError("onnxruntime required for .onnx models.")

            _log.info(f"Loading YOLO ONNX Engine: {artifacts_onnx_path}")
            # Use safe provider detection or fallback to hardcoded for speed
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(artifacts_onnx_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        else:
            self.engine_type = "torch"
            try:
                from ultralytics import YOLO
            except ImportError:
                raise ImportError("ultralytics required for .pt/.safetensors models. Please install it.")

            _log.info(f"Loading YOLO PyTorch Engine: {artifacts_path}")
            self.model = YOLO(str(artifacts_path))
            self.model.to(device)

        # Common Mapping
        self.label_map = {
            0: DocItemLabel.CAPTION,
            1: DocItemLabel.FOOTNOTE,
            2: DocItemLabel.FORMULA,
            3: DocItemLabel.LIST_ITEM,
            4: DocItemLabel.PAGE_FOOTER,
            5: DocItemLabel.SECTION_HEADER,
            6: DocItemLabel.PICTURE,
            7: DocItemLabel.SECTION_HEADER,
            8: DocItemLabel.TABLE,
            9: DocItemLabel.TEXT,
            10: DocItemLabel.SECTION_HEADER, # Map Title to Section Header
        }

    @classmethod
    def get_options_type(cls) -> type[LayoutOptions]:
        return LayoutOptions

    @staticmethod
    def download_models(
        local_dir: Optional[Path] = None,
        force: bool = False,
        progress: bool = False,
        layout_model_config: LayoutModelConfig = LayoutOptions().model_spec,  # use default
    ) -> Path:
        return download_hf_model(
            repo_id=layout_model_config.repo_id,
            revision=layout_model_config.revision,
            local_dir=local_dir,
            force=force,
            progress=progress,
        )

    def preprocess_onnx(self, image: Image.Image):
        img_w, img_h = image.size
        scale = min(self.img_size / img_w, self.img_size / img_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        img_resized = image.resize((new_w, new_h))
        canvas = Image.new("RGB", (self.img_size, self.img_size), (114, 114, 114))
        canvas.paste(img_resized, (0, 0))
        img_data = np.array(canvas).transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(img_data, axis=0), scale

    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union of two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def apply_nms(self, boxes, scores, iou_threshold=0.45):
        """Simple Non-Maximum Suppression to remove redundant overlapping boxes."""
        if len(boxes) == 0:
            return []
        indices = np.argsort(scores)[::-1]
        keep = []
        while len(indices) > 0:
            current = indices[0]
            keep.append(current)
            if len(indices) == 1:
                break
            ious = np.array(
                [self.calculate_iou(boxes[current], boxes[i]) for i in indices[1:]]
            )
            indices = indices[1:][ious < iou_threshold]
        return keep

    def predict_layout(
        self,
        conv_res: ConversionResult,
        pages: Sequence[Page],
    ) -> Sequence[LayoutPrediction]:
        layout_predictions: List[LayoutPrediction] = []

        for page in pages:
            if not page._backend or not page._backend.is_valid():
                layout_predictions.append(LayoutPrediction())
                continue

            if page.parsed_page is None:
                page.parsed_page = page._backend.get_segmented_page()
            text_cells = page.cells if page.cells else []
            img = page.get_image(scale=1.0)

            # Unified detections format: [x1, y1, x2, y2, confidence, class_id]
            final_detections = []

            if self.engine_type == "onnx":
                input_tensor, scale = self.preprocess_onnx(img)
                with TimeRecorder(conv_res, "layout"):
                    outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

                # YOLOv8 ONNX output: [1, 84, 8400] -> [8400, 84]
                preds = np.squeeze(outputs[0]).T
                scores = np.max(preds[:, 4:], axis=1)
                mask = scores > 0.3

                raw_boxes = []
                raw_scores = []
                for i in np.where(mask)[0]:
                    cx, cy, w, h = preds[i, 0:4]
                    raw_boxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
                    raw_scores.append(scores[i])

                if raw_boxes:
                    # Apply NMS specifically for ONNX raw output
                    keep_indices = self.apply_nms(np.array(raw_boxes), raw_scores)
                    for idx in keep_indices:
                        b = raw_boxes[idx]
                        cls_id = np.argmax(preds[np.where(mask)[0][idx], 4:])
                        final_detections.append([b[0], b[1], b[2], b[3], raw_scores[idx], cls_id])
                # Scale needs to be applied later for ONNX
            else:
                # PyTorch / Ultralytics path (NMS is handled by the library)
                with TimeRecorder(conv_res, "layout"):
                    results = self.model.predict(img, imgsz=self.img_size, conf=0.3, verbose=False)
                res = results[0]
                scale = 1.0
                for box in res.boxes:
                    b = box.xyxy[0].cpu().numpy()
                    final_detections.append([b[0], b[1], b[2], b[3], box.conf.item(), int(box.cls.item())])

            # Common Post-processing (Cell Matching)
            clusters = []
            assigned_cell_ids = set() # Track cell IDs per page to avoid duplicates

            # [NEW] Priority map: Header > Table > Text
            # This ensures headers "claim" their text cells first even if boxes overlap
            priority_map = {
                DocItemLabel.TITLE: 0,
                DocItemLabel.SECTION_HEADER: 1,
                DocItemLabel.TABLE: 2,
                DocItemLabel.PICTURE: 3,
                DocItemLabel.TEXT: 10
            }

            # Sort by priority first, then by confidence
            final_detections.sort(key=lambda x: (
                priority_map.get(self.label_map.get(int(x[5]), DocItemLabel.TEXT), 99),
                -x[4]
            ))

            for i, det in enumerate(final_detections):
                x1, y1, x2, y2 = det[0]/scale, det[1]/scale, det[2]/scale, det[3]/scale

                matched_cells = []
                for cell in text_cells:
                    # [STRICT] Skip if this cell was already assigned to a previous cluster
                    if id(cell) in assigned_cell_ids:
                        continue

                    cb = cell.rect.to_bounding_box()
                    # Intersection check
                    if not (cb.r < x1 or cb.l > x2 or cb.b < y1 or cb.t > y2):
                        matched_cells.append(cell)
                        assigned_cell_ids.add(id(cell))

                class_id = int(det[5])
                label = self.label_map.get(class_id, DocItemLabel.TEXT)

                clusters.append(Cluster(
                    id=i, label=label,
                    confidence=float(det[4]), cells=matched_cells,
                    bbox=BoundingBox(l=x1, t=y1, r=x2, b=y2, coord_origin=CoordOrigin.TOPLEFT)
                ))

            # [FIX] Restore orphan recovery: Capture text that YOLO missed
            orphan_cells = [c for c in text_cells if id(c) not in assigned_cell_ids]
            if orphan_cells:
                clusters.append(Cluster(
                    id=len(clusters), label=DocItemLabel.TEXT,
                    bbox=BoundingBox(l=0, t=0, r=page.size.width, b=page.size.height, coord_origin=CoordOrigin.TOPLEFT),
                    confidence=1.0, cells=orphan_cells
                ))

            # Bypass LayoutPostprocessor as YOLO labels are already accurate
            prediction = LayoutPrediction(clusters=clusters)
            page.predictions.layout = prediction
            layout_predictions.append(prediction)

        return layout_predictions
