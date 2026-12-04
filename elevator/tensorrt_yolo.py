"""Use JetPack's native TensorRT with the existing Python YOLOE consumers."""

import ctypes as ct
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from weakref import finalize

import numpy as np


BINDINGS = {"images": [1, 3, 384, 640], "output0": [1, 300, 38], "output1": [1, 32, 96, 160]}


class TensorRTError(RuntimeError):
    """The selected TensorRT detector could not perform inference."""


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TensorRTYolo:
    """Single-frame segmentation detector, owned by the perception worker."""

    def __init__(self, engine_path, weights_path, classes, device):
        self.engine_path = Path(engine_path).expanduser().resolve()
        device = str(device).removeprefix("cuda:")
        if not device.isascii() or not device.isdecimal():
            raise ValueError("--yolo-engine 需要 GPU 设备号，例如 --device 0")
        gpu_index = int(device)
        if self.engine_path.suffix != ".engine":
            raise ValueError("--yolo-engine 需要原生 TensorRT .engine 文件")
        metadata_path = self.engine_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        if (metadata.get("schema") != 1 or metadata.get("bindings") != BINDINGS
                or metadata.get("end2end") is not True):
            raise ValueError(f"TensorRT 引擎的 YOLOE 输入或输出格式不符：{metadata_path}")
        if not classes or metadata.get("classes") != classes:
            raise ValueError(f"TensorRT 引擎的提示词或顺序与当前配置不同：{metadata_path}")
        if (metadata.get("model_name") != weights_path.name
                or metadata.get("model_sha256") != file_sha256(weights_path)):
            raise ValueError("TensorRT 引擎与当前 YOLOE 权重不符")
        if metadata.get("engine_sha256") != file_sha256(self.engine_path):
            raise ValueError(f"TensorRT 引擎校验失败：{self.engine_path}")

        import torch
        import ultralytics
        from ultralytics.data.augment import LetterBox
        from ultralytics.models.yolo.segment.predict import SegmentationPredictor

        if metadata.get("ultralytics") != ultralytics.__version__:
            raise ValueError("TensorRT 引擎的 Ultralytics 后处理版本与当前环境不同")
        self.torch = torch
        self.letterbox = LetterBox(new_shape=tuple(BINDINGS["images"][-2:]), auto=False)
        self.predictor = SegmentationPredictor(overrides={"verbose": False, "device": "cpu", "task": "segment"})
        self.predictor.model = SimpleNamespace(names=dict(enumerate(classes)), end2end=True)
        self.predictor.batch = (["image0"],)
        self.boxes = np.empty(BINDINGS["output0"], dtype=np.float32)
        self.prototypes = np.empty(BINDINGS["output1"], dtype=np.float32)
        self.gpu_ms = ct.c_float()

        library_path = self.engine_path.with_name("librebot_yolo_trt.so")
        array_type = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        try:
            library = ct.CDLL(str(library_path))
        except OSError as exc:
            raise TensorRTError(f"加载 TensorRT 接口失败：{exc}") from exc
        library.rebot_yolo_open.argtypes = [ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_size_t]
        library.rebot_yolo_open.restype = ct.c_void_p
        library.rebot_yolo_infer.argtypes = [ct.c_void_p, array_type, array_type, array_type,
                                             ct.POINTER(ct.c_float), ct.c_char_p, ct.c_size_t]
        library.rebot_yolo_infer.restype = ct.c_int
        library.rebot_yolo_close.argtypes = [ct.c_void_p]
        library.rebot_yolo_close.restype = None
        library.rebot_yolo_gpu_name.argtypes = [ct.c_void_p]
        library.rebot_yolo_gpu_name.restype = ct.c_char_p
        library.rebot_yolo_trt_version.argtypes = []
        library.rebot_yolo_trt_version.restype = ct.c_int
        self.error = ct.create_string_buffer(1024)
        self.handle = library.rebot_yolo_open(str(self.engine_path).encode(), gpu_index, self.error, len(self.error))
        if not self.handle:
            raise TensorRTError(f"TensorRT 初始化失败：{self.error.value.decode(errors='replace')}")
        self.library = library
        self.close = finalize(self, library.rebot_yolo_close, self.handle)
        self.device = f"cuda:{gpu_index}"
        self.gpu_name = library.rebot_yolo_gpu_name(self.handle).decode()
        self.runtime = library.rebot_yolo_trt_version()

    def predict(self, image, *, verbose=False, device=None, conf=0.25, iou=0.45):
        if not self.close.alive:
            raise TensorRTError("TensorRT 检测器已关闭")
        resized = self.letterbox(image=image)
        model_input = np.ascontiguousarray(resized[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        model_input /= 255.0
        if not self.library.rebot_yolo_infer(self.handle, model_input, self.boxes, self.prototypes,
                                             ct.byref(self.gpu_ms), self.error, len(self.error)):
            raise TensorRTError(f"TensorRT 推理失败：{self.error.value.decode(errors='replace')}")
        self.predictor.args.conf, self.predictor.args.iou = conf, iou
        output = (self.torch.from_numpy(self.boxes), self.torch.from_numpy(self.prototypes))
        with self.torch.inference_mode():
            return self.predictor.postprocess(output, self.torch.from_numpy(model_input), [image])
