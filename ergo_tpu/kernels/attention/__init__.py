"""Group D: attention kernels (DESIGN §2.4, §5.2)."""
from ergo_tpu.kernels.attention.api import (attend_decode_global, attend_decode_local, attend_prefill_global,
                                            attend_prefill_local)

__all__ = ["attend_decode_local", "attend_decode_global", "attend_prefill_local", "attend_prefill_global"]
