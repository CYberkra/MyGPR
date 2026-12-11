"""Names shared by the automatic background tool and its project job."""

DEFAULT_BACKGROUND_MODE = "frozen_v2"

BACKGROUND_MODES = {
    DEFAULT_BACKGROUND_MODE: "冻结 V2",
    "dual_protection": "双保护",
    "period_finetuned": "周期续训",
    "weak_trace": "逐道弱反射监督",
    "time_band_auto": "时间带 · 自动",
    "time_band_forced": "时间带 · 强制首选（试验）",
}

BACKGROUND_HINTS = {
    "dual_protection": "仅修改早时窗，需逐道离地高",
    "time_band_auto": "实测回退 V2，需逐道离地高",
    "time_band_forced": "可能放大伪影，需逐道离地高",
}
