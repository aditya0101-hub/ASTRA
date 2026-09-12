"""
controller package — controller CSV loading, feature engineering, logging.

Attribute access is lazy (PEP 562) rather than eager. The names re-exported
here are unchanged, but importing them up front made `import controller`
pull in .features -> core.data_models -> core/__init__ -> core.video_features
-> OpenCV.

That matters for recording. scripts/launcher.py runs on the machine flying
the sim and needs only the logger and pygame; START_RECORDING.bat verifies
obs-websocket-py and pygame and says nothing about OpenCV. Eagerly importing
.features here would have made cv2 a hard requirement to record a session,
which is a dependency the recording path has no use for.

Submodule imports (`from controller.logger import ControllerRecorder`,
`from controller.features import load_controller_csv`) are unaffected and
remain the preferred form.
"""

_LAZY = {
    "load_controller_csv":       "controller.features",
    "engineer_features":         "controller.features",
    "sync_and_fuse":             "controller.features",
    "detect_sync_offset":        "controller.features",
    "generate_precise_feedback": "controller.features",
    "log_controller":            "controller.logger",
    "ControllerRecorder":        "controller.logger",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'controller' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
