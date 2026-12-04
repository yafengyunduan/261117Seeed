"""Build the YOLOE FP16 and PP-OCRv6 FP32 engines on Jetson with TensorRT 8.5."""
import os
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from elevator import ocr
from elevator.tensorrt_yolo import BINDINGS, file_sha256
from utils.yolo_utils import resolve_yolo_model_path


def export_yolo(work_dir):
    import onnx
    import torch
    import ultralytics
    import yaml

    cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text())["yolo"]
    classes = cfg["custom_classes"]
    if not cfg["use_world"] or not classes:
        raise ValueError("TensorRT YOLOE requires the configured text prompts")
    weights = resolve_yolo_model_path(cfg["model_name"], ROOT)
    clip = ROOT / "mobileclip2_b.ts"
    for path in (weights, clip):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run scripts/check_runtime_assets.py --download")

    build_weights = work_dir / weights.name
    shutil.copyfile(weights, build_weights)
    torch.set_num_threads(4)
    model = ultralytics.YOLO(str(build_weights))
    model.set_classes(classes)
    model.model.float().eval()
    with torch.inference_mode():
        # Ultralytics 8.4.35 removes the one-to-many branch during export.
        # Fuse the prompt embeddings while both branches are still present.
        model.model.model[-1].fuse(model.model.pe)
    exported = Path(model.export(
        format="onnx", imgsz=(384, 640), batch=1, device="cpu", dynamic=False,
        simplify=False, nms=False, opset=13, half=False,
    ))
    graph = onnx.load(exported)
    onnx.checker.check_model(graph, full_check=True)
    bindings = {
        node.name: [dim.dim_value for dim in node.type.tensor_type.shape.dim]
        for node in (*graph.graph.input, *graph.graph.output)
    }
    metadata = {entry.key: entry.value for entry in graph.metadata_props}
    if bindings != BINDINGS or metadata.get("end2end") != "True":
        raise ValueError(f"Unexpected YOLOE export bindings: {bindings}")
    return exported, {
        "schema": 1,
        "classes": classes,
        "end2end": True,
        "ultralytics": ultralytics.__version__,
        "model_name": weights.name,
        "model_sha256": file_sha256(weights),
        "clip_sha256": file_sha256(clip),
        "bindings": bindings,
        "precision": "FP16",
    }


def export_ocr(work_dir):
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort
    import rapidocr

    source = Path(rapidocr.__file__).resolve().parent / "models" / ocr.CPU_MODEL_NAME
    ocr._require_file(source, ocr.CPU_MODEL_SHA256)
    ocr._require_file(ocr.DEFAULT_MODEL_DIR / ocr.DICTIONARY_NAME, ocr.DICTIONARY_SHA256)
    model = onnx.load(source)
    graph = model.graph
    if graph.input[0].name != "x" or graph.output[0].name != "fetch_name_0":
        raise ValueError("Unexpected PP-OCRv6 export bindings")
    graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    graph.initializer.append(helper.make_tensor("ocr_top_k", TensorProto.INT64, [1], [1]))
    graph.node.extend([
        helper.make_node("TopK", ["fetch_name_0", "ocr_top_k"], ["scores", "token_ids_i64"], axis=2),
        helper.make_node("Cast", ["token_ids_i64"], ["token_ids"], to=TensorProto.INT32),
    ])
    del graph.output[:]
    graph.output.extend([
        helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, "time", 1]),
        helper.make_tensor_value_info("token_ids", TensorProto.INT32, [1, "time", 1]),
    ])
    raw = work_dir / "rec_top1_raw.onnx"
    exported = work_dir / "rec_top1.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, raw)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(exported)
    ort.InferenceSession(str(raw), sess_options=opts, providers=["CPUExecutionProvider"])
    optimized = onnx.load(exported)
    if any(node.domain not in ("", "ai.onnx") for node in optimized.graph.node):
        raise ValueError("PP-OCRv6 export has ONNX Runtime-specific operators")
    onnx.checker.check_model(optimized, full_check=True)
    return exported, {
        "schema": 1,
        "output": "ppocrv6_ctc_top1",
        "precision": "FP32 without TF32",
        "model_sha256": ocr.CPU_MODEL_SHA256,
        "dictionary_sha256": ocr.DICTIONARY_SHA256,
    }


def build_engine(trtexec, exported, engine, metadata, flags):
    print(f"Building {engine.name}", flush=True)
    subprocess.run([
        trtexec, f"--onnx={exported}", f"--saveEngine={engine}",
        "--memPoolSize=workspace:512", "--avgTiming=1", "--heuristic", "--buildOnly",
        *flags,
    ], check=True)
    if engine.stat().st_size == 0:
        raise RuntimeError(f"TensorRT wrote an empty engine: {engine.name}")
    metadata.update(onnx_sha256=file_sha256(exported), engine_sha256=file_sha256(engine))
    engine.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    trtexec = os.environ.get("TRTEXEC", "/usr/src/tensorrt/bin/trtexec")
    if not shutil.which(trtexec):
        raise SystemExit("trtexec was not found. Install JetPack TensorRT 8.5 or set TRTEXEC.")
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).expanduser()
    models = ROOT / "models"
    yolo_target = models / "261120_yoloe_tensorrt"
    ocr_target = models / "261120_ppocrv6_tensorrt"
    for target in (yolo_target, ocr_target):
        if target.exists():
            raise SystemExit(f"Move {target} aside before rebuilding engines.")

    models.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".tensorrt-build-", dir=models) as temporary:
        work_dir = Path(temporary)
        yolo_dir = work_dir / yolo_target.name
        ocr_dir = work_dir / ocr_target.name
        yolo_dir.mkdir()
        ocr_dir.mkdir()
        library = yolo_dir / "librebot_yolo_trt.so"
        subprocess.run([
            os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-fPIC", "-shared",
            "-Wno-deprecated-declarations", f"-I{cuda_home / 'include'}",
            f"-L{cuda_home / 'lib64'}", f"-Wl,-rpath,{cuda_home / 'lib64'}",
            "-o", str(library), str(ROOT / "elevator/tensorrt_yolo.cpp"),
            "-lnvinfer", "-lnvinfer_plugin", "-lcudart",
        ], check=True)
        shutil.copyfile(library, ocr_dir / "librebot_ocr_trt.so")

        model, metadata = export_yolo(work_dir)
        build_engine(trtexec, model, yolo_dir / "yoloe-26l-seg.engine", metadata, ["--fp16"])
        model, metadata = export_ocr(work_dir)
        build_engine(trtexec, model, ocr_dir / "PP-OCRv6_rec_small.engine", metadata, [
            "--noTF32", "--minShapes=x:1x3x48x320", "--optShapes=x:1x3x48x320",
            "--maxShapes=x:1x3x48x640",
        ])
        yolo_dir.rename(yolo_target)
        try:
            ocr_dir.rename(ocr_target)
        except OSError:
            yolo_target.rename(yolo_dir)
            raise
    print("TensorRT engines are ready. Run scripts/rebot-run --dry-run.")


if __name__ == "__main__":
    main()
