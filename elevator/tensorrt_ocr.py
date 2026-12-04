"""Run PP-OCRv6 on JetPack's TensorRT and reuse RapidOCR's crop pipeline."""

import ctypes as ct
import json
from pathlib import Path
from weakref import finalize

import numpy as np
from rapidocr.ch_ppocr_rec import TextRecognizer
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

from .ocr import (CPU_MODEL_NAME, CPU_MODEL_SHA256, DICTIONARY_NAME, DICTIONARY_SHA256,
                  RecognitionOnlyOCR, _recognizer_config, _require_file, _warmup)


class TensorRTRecognitionSession:
    """A single worker owns the native context and submits one crop at a time."""

    def __init__(self, engine_path, gpu_index):
        lib = ct.CDLL(str(engine_path.with_name("librebot_ocr_trt.so")))
        floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        indices = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        lib.rebot_ocr_open.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ct.c_int), ct.c_char_p, ct.c_size_t]
        lib.rebot_ocr_open.restype = ct.c_void_p
        lib.rebot_ocr_infer.argtypes = [ct.c_void_p, floats, ct.c_int, indices, floats,
                                       ct.POINTER(ct.c_float), ct.c_char_p, ct.c_size_t]
        lib.rebot_ocr_infer.restype = ct.c_int
        lib.rebot_ocr_close.argtypes = [ct.c_void_p]
        lib.rebot_ocr_close.restype = None
        lib.rebot_ocr_gpu_name.argtypes = [ct.c_void_p]
        lib.rebot_ocr_gpu_name.restype = ct.c_char_p
        lib.rebot_yolo_trt_version.argtypes = []
        lib.rebot_yolo_trt_version.restype = ct.c_int
        self.error = ct.create_string_buffer(1024)
        steps = ct.c_int()
        self.handle = lib.rebot_ocr_open(str(engine_path).encode(), gpu_index, ct.byref(steps),
                                         self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode(errors="replace"))
        self.close = finalize(self, lib.rebot_ocr_close, self.handle)
        self.infer = lib.rebot_ocr_infer
        self.max_steps = steps.value
        self.gpu_name = lib.rebot_ocr_gpu_name(self.handle).decode()
        self.runtime = lib.rebot_yolo_trt_version()
        self.last_gpu_ms = 0.

    def __call__(self, batch):
        if not self.close.alive:
            raise RuntimeError("TensorRT OCR 已关闭")
        if (batch.ndim != 4 or batch.shape[1:3] != (3, 48)
                or not 320 <= batch.shape[3] <= 640 or not len(batch)):
            raise ValueError(f"TensorRT OCR 输入尺寸不符：{batch.shape}")
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        ids = np.empty((len(batch), self.max_steps), dtype=np.int32)
        scores = np.empty((len(batch), self.max_steps), dtype=np.float32)
        elapsed = ct.c_float()
        steps = None
        self.last_gpu_ms = 0.
        for image, token_ids, probabilities in zip(batch, ids, scores):
            count = self.infer(self.handle, image, batch.shape[3], token_ids, probabilities,
                               ct.byref(elapsed), self.error, len(self.error))
            if not count:
                raise RuntimeError(f"TensorRT OCR 推理失败：{self.error.value.decode(errors='replace')}")
            if steps is not None and count != steps:
                raise RuntimeError("同一 OCR 批次的时间步数不一致")
            steps = count
            self.last_gpu_ms += elapsed.value
        ids, scores = ids[:, :steps], scores[:, :steps]
        if np.any((ids < 0) | (ids >= 18710)) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise RuntimeError("TensorRT OCR 返回了无效的标签或置信度")
        return ids, scores


class TensorRTTextRecognizer(TextRecognizer):
    """Keep the pinned recognizer's sorting, normalization and output order."""

    def __init__(self, cfg, dictionary, session):
        self.cfg = cfg
        self.rec_batch_num = cfg.rec_batch_num
        self.rec_image_shape = cfg.rec_img_shape
        self.RTL_LANGS = set()  # Pinned Chinese PP-OCRv6 config.
        self.decoder = CTCLabelDecode(character_path=dictionary)
        self.session = session

    def postprocess_op(self, predictions, return_word_box=False, **kwargs):
        ids, scores = predictions
        return self.decoder.decode(ids, scores, return_word_box, remove_duplicate=True, **kwargs)


def build_tensorrt_ocr(threads, gpu_index, model_dir, engine_path):
    import rapidocr
    from rapidocr.utils.log import logger

    logger.setLevel("WARNING")
    engine_path = Path(engine_path).expanduser().resolve()
    if engine_path.suffix != ".engine":
        raise ValueError("--ocr-engine 需要原生 TensorRT .engine 文件")
    metadata = json.loads(engine_path.with_suffix(".json").read_text())
    if (metadata.get("schema") != 1 or metadata.get("output") != "ppocrv6_ctc_top1"
            or metadata.get("model_sha256") != CPU_MODEL_SHA256
            or metadata.get("dictionary_sha256") != DICTIONARY_SHA256):
        raise ValueError("TensorRT OCR 引擎与当前 PP-OCRv6 模型或字典规格不符")
    model = Path(rapidocr.__file__).resolve().parent / "models" / CPU_MODEL_NAME
    _require_file(model, CPU_MODEL_SHA256)
    dictionary = model_dir / DICTIONARY_NAME
    _require_file(dictionary, DICTIONARY_SHA256)
    engine_hash = _require_file(engine_path, metadata["engine_sha256"])
    cfg = _recognizer_config(threads, "onnxruntime", model, 0, dictionary)
    session = TensorRTRecognitionSession(engine_path, gpu_index)
    try:
        rec = TensorRTTextRecognizer(cfg, dictionary, session)
        warmup_ms = _warmup(rec)
    except Exception:
        session.close()
        raise
    return RecognitionOnlyOCR(rec), {
        "actual_backend": "tensorrt_cuda",
        "actual_device": f"cuda:{gpu_index}",
        "actual_session_class": f"{__name__}.TensorRTRecognitionSession",
        "gpu_name": session.gpu_name,
        "runtime": session.runtime,
        "warmup_ms": warmup_ms,
        "warmup_gpu_ms": session.last_gpu_ms,
        "model_path": str(model),
        "model_sha256": CPU_MODEL_SHA256,
        "dictionary_sha256": DICTIONARY_SHA256,
        "engine_path": str(engine_path),
        "engine_sha256": engine_hash,
    }
