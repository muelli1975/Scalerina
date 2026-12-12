"""Models and devices offered by the app."""
from dataclasses import dataclass
from pathlib import Path
import os

from video_diffusion_config import RECAVSR, VIDEO_MODELS

GPU_DEVICE = "NVIDIA"
LANCZOS = "lanczos"
CPU_DEVICE = "CPU"
RELATIVE_TARGETS = {"1×": 1, "2×": 2, "4×": 4}
FLASHVSR_TURBO = "flashvsr_turbo"
FLASHVSR_RUNTIME = Path(__file__).resolve().parent / "flashvsr-plus"

LIVEACTION_MODEL = "2xLiveActionV1_SPAN_490000.onnx"
CLEARREALITY_MODEL = "4x-ClearRealityV1.onnx"
SPANKENDATA_MODEL = "4xSPANkendata_fp32.onnx"
PUREPHOTO_MODEL = "4xPurePhoto-Span.onnx"
NOMOS_MODEL = "4xNomos8k_span_otf_medium_fp32_opset17.onnx"
NOMOS_STRONG_MODEL = "4xNomos8k_span_otf_strong_fp32_opset17.onnx"
NOMOS_MULTIJPG_MODEL = "4xNomosUni_span_multijpg_fp32_opset17.onnx"
NOMOS_MULTIJPG_LDL_MODEL = "2xNomosUni_span_multijpg_ldl_fp32_opset17.onnx"
ANISD_MODEL = "2x_AniSD_G6i1_SPAN_215K_fp32_opset17.onnx"
NOMOS_UNI_MODEL = "2xNomosUni_compact_otf_medium_fp32_opset17.onnx"
LSDIR_COMPACT_MODEL = "4xLSDIRCompactC3_fp32_opset17.onnx"
REAL_GENERAL_MODEL = "realesr_general_x4v3_fp32_opset17.onnx"
REAL_WDN_MODEL = "realesr_general_wdn_x4v3_fp32_opset17.onnx"
PULSE_FAST_MODEL = "2x_pulse_fast.onnx"
NERVE_MODEL = "4x_NERVE_OTF_gan_1x3xHxW_fp32_op20.onnx"
OPENPROTEUS_MODEL = "2x_OpenProteus_Compact_i2_70K_fp32_opset17.onnx"
REMASTER_DRUNET_MODEL = "1xRemaster_DRUNet.onnx"
RGB_MAX_DENOISE_MODEL = "1x-RGB-max-Denoise.onnx"
NVENC_ONNX_MODELS = {"liveaction": LIVEACTION_MODEL, "clearreality": CLEARREALITY_MODEL,
                    "purephoto": PUREPHOTO_MODEL, "spankendata": SPANKENDATA_MODEL,
                    "nomos": NOMOS_MODEL, "nomos_strong": NOMOS_STRONG_MODEL,
                    "nomos_multijpg": NOMOS_MULTIJPG_MODEL,
                    "nomos_multijpg_ldl": NOMOS_MULTIJPG_LDL_MODEL,
                    "anisd": ANISD_MODEL, "nomos_uni": NOMOS_UNI_MODEL,
                    "lsdir_c3": LSDIR_COMPACT_MODEL, "real_general": REAL_GENERAL_MODEL,
                    "real_wdn": REAL_WDN_MODEL, "openproteus": OPENPROTEUS_MODEL,
                    "nerve": NERVE_MODEL, "pulse_fast": PULSE_FAST_MODEL,
                    "remaster_drunet": REMASTER_DRUNET_MODEL, "rgb_max_denoise": RGB_MAX_DENOISE_MODEL}
NVENC_ONNX_TWO_PASS_MODELS = {key: name[:-5] + "_2pass.onnx"
                            for key, name in NVENC_ONNX_MODELS.items()
                            if key not in {"nerve", "pulse_fast", "spankendata", "remaster_drunet",
                                           "rgb_max_denoise"}}
# Resize follows inference at the model's native scale.
ONNX_RESIZE = {method: "lanczos4" for method in NVENC_ONNX_MODELS}


def model_name(method, device):
    name = METHODS[method].name
    if device == GPU_DEVICE:
        if method in NVENC_ONNX_MODELS:
            return f"{name} (TensorRT)"
        if method == FLASHVSR_TURBO or method in VIDEO_MODELS:
            return f"{name} (CUDA)"
    if method in NVENC_ONNX_MODELS:
        return f"{name} ({device})"
    return name


@dataclass(frozen=True)
class Method:
    name: str
    filename_label: str
    scale: int


METHODS = {
    "liveaction": Method("2× LiveActionV1 SPAN", "LiveActionV1-SPAN-x2", 2),
    "pulse_fast": Method("2× PULSE Fast", "PULSE-Fast-x2", 2),
    "openproteus": Method("2× OpenProteus Compact i2", "OpenProteus-Compact-x2", 2),
    "clearreality": Method("4× ClearRealityV1", "ClearRealityV1-SPAN-x4", 4),
    "purephoto": Method("4× PurePhoto SPAN", "PurePhoto-SPAN-x4", 4),
    "spankendata": Method("4× SPANkendata", "SPANkendata-x4", 4),
    "nomos": Method("4× Nomos8k SPAN OTF Medium", "Nomos8k-SPAN-OTF-Medium-x4", 4),
    "nomos_strong": Method("4× Nomos8k SPAN OTF Strong", "Nomos8k-SPAN-OTF-Strong-x4", 4),
    "nerve": Method("4× NERVE OTF GAN", "NERVE-OTF-GAN-x4", 4),
    "nomos_multijpg": Method("4× NomosUni SPAN MultiJPG", "NomosUni-SPAN-MultiJPG-x4", 4),
    "nomos_multijpg_ldl": Method("2× NomosUni SPAN MultiJPG LDL", "NomosUni-SPAN-MultiJPG-LDL-x2", 2),
    "nomos_uni": Method("2× NomosUni Compact OTF Medium", "NomosUni-Compact-OTF-Medium-x2", 2),
    "lsdir_c3": Method("4× LSDIR Compact C3", "LSDIR-Compact-C3-x4", 4),
    "real_general": Method("Real-ESRGAN General 4× v3", "RealESR-General-v3-x4", 4),
    "real_wdn": Method("Real-ESRGAN General WDN 4× v3", "RealESR-General-WDN-v3-x4", 4),
    "anisd": Method("2× AniSD G6i1 SPAN", "AniSD-SPAN-x2", 2),
    "remaster_drunet": Method("1× Remaster DRUNet", "Remaster-DRUNet-x1", 1),
    "rgb_max_denoise": Method("1× RGB max Denoise", "RGB-max-Denoise-x1", 1),
}

if os.name == "nt":
    METHODS[FLASHVSR_TURBO] = Method("FlashVSR+ Turbo", "FlashVSR-Plus-Turbo", 4)

    METHODS["fastvr"] = Method("FastVR", "FastVR", 4)
    METHODS[RECAVSR] = Method("ReCaVSR INT8", "ReCaVSR-INT8", 4)


METHODS[LANCZOS] = Method("Lanczos", "Lanczos", 1)


METHOD_GROUPS = (
    ("Realfilm und Digitalvideo", ("liveaction", "openproteus")),
    ("Schnelle Allrounder", ("pulse_fast", "real_wdn", "real_general")),
    ("Saubere Aufnahmen", ("clearreality", "purephoto", "spankendata")),
    ("Kleine und komprimierte Vorlagen", ("nomos_multijpg_ldl", "nomos_multijpg", "lsdir_c3")),
    ("Bereinigung bei Originalgröße", ("remaster_drunet", "rgb_max_denoise")),
    ("Detailrekonstruktion", ("nomos_uni", "nerve", "nomos", "nomos_strong")),
    ("Zeichnungen und Anime", ("anisd",)),
    ("Generative Videorestaurierung", ("fastvr", FLASHVSR_TURBO, RECAVSR)),
)


def methods_for_device(device):
    return tuple(method for method in METHODS
                 if device == GPU_DEVICE or (method != FLASHVSR_TURBO and method not in VIDEO_MODELS))


def grouped_methods(available):
    for category, methods in METHOD_GROUPS:
        group = tuple(method for method in methods if method in available)
        if group:
            yield category, group
