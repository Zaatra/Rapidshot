"""rapidshot-ort: RapidShot's GPU tensors into ONNX Runtime's DirectML provider.

Inference on any DirectX 12 GPU, Intel, AMD or NVIDIA, on a frame that never
leaves it. A package of its own, so that RapidShot does not depend on ONNX
Runtime. ::

    import rapidshot, rapidshot_ort

    frame = rapidshot.create().grab_frame()     # None while nothing changes
    with frame:
        converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float16")
        session = rapidshot_ort.Session("model.onnx", converter)
        tensor = converter.process(frame)
        session.verify(tensor)          # once: is it really reading this tensor?
        outputs = session.run(tensor)   # {output name: numpy.ndarray}
"""
from rapidshot_ort._capi import OrtBridgeError
from rapidshot_ort.session import Session, TensorInfo

__version__ = "0.1.0"

__all__ = ["OrtBridgeError", "Session", "TensorInfo"]
