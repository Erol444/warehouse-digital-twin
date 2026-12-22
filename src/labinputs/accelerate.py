"""Optional live-only Core ML sessions. Retain the original CPU sessions as fallbacks."""

import platform
import warnings

import numpy as np
import onnxruntime as ort

from tracking import ASSETS

CHUNK = 16


def _session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    # Leave the ONNX operator graph intact for the Core ML partitioner.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if name == "osnet":
        options.add_free_dimension_override_by_name("n", CHUNK)
    settings = {
        "ModelFormat": "NeuralNetwork" if name == "osnet" else "MLProgram",
        "MLComputeUnits": "ALL",
        "RequireStaticInputShapes": "1",
    }
    model = ort.InferenceSession(
        str(ASSETS / f"{name}.onnx"),
        options,
        providers=[("CoreMLExecutionProvider", settings), "CPUExecutionProvider"],
    )
    if "CoreMLExecutionProvider" not in model.get_providers():
        raise RuntimeError("Core ML session unavailable")
    # Compile before opening any metered streams.
    arg = model.get_inputs()[0]
    model.run(None, {arg.name: np.zeros(arg.shape, dtype=np.float32)})
    return model


class _LiveSession:
    """Match ONNX Runtime's run interface and fall back per model on failure."""

    def __init__(self, name, cpu):
        self.name, self.cpu = name, cpu
        try:
            self.accelerated = _session(name)
        except Exception as error:
            self._fallback(error)

    def _fallback(self, error):
        self.accelerated = None
        warnings.warn(
            f"{self.name} Core ML failed ({type(error).__name__}), using CPU",
            RuntimeWarning,
            stacklevel=2,
        )

    def run(self, outputs, inputs):
        session = self.accelerated
        if session is not None:
            try:
                if self.name == "contact":
                    return session.run(outputs, inputs)
                # A different crop count can trigger a full Core ML recompile.
                crops = inputs["crop"]
                result = np.empty((len(crops), 512), np.float32)
                for start in range(0, len(crops), CHUNK):
                    group = crops[start : start + CHUNK]
                    batch = np.zeros((CHUNK, *group.shape[1:]), np.float32)
                    batch[: len(group)] = group
                    features = session.run(outputs, {"crop": batch})[0]
                    result[start : start + len(group)] = features[: len(group)]
                return [result]
            except Exception as error:
                self._fallback(error)
        return self.cpu.run(outputs, inputs)


def configure(detector, backend):
    """Use Core ML on Apple Silicon only. Keep reference and offline programs on CPU."""
    if backend == "cpu":
        return
    if (
        platform.machine() != "arm64"
        or "CoreMLExecutionProvider" not in ort.get_available_providers()
    ):
        if backend == "coreml":
            warnings.warn(
                "Core ML unavailable, using CPU", RuntimeWarning, stacklevel=2
            )
        return
    # The 36-view test had long stalls with concurrent MLProgram calls.
    # Accelerate only the batched appearance model by default.
    if backend == "coreml" and detector.contact is not None:
        detector.contact = _LiveSession("contact", detector.contact)
    detector.reid = _LiveSession("osnet", detector.reid)


def backends(detector):
    return {
        name: "coreml" if getattr(session, "accelerated", None) is not None else "cpu"
        for name, session in (("contact", detector.contact), ("osnet", detector.reid))
        if session is not None
    }
