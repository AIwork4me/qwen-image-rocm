# QIR-A7-FA2 minimal aiter carrier: stub for the build-time generated module
# aiter.ops.triton.utils._triton (produced by a full AITER build; not in git).
# Only arch_info.get_arch() is consumed by config_utils.py in our import chain.
def get_arch() -> str:
    import torch
    if not torch.cuda.is_available():
        return "unknown"
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    gcn = getattr(props, "gcnArchName", None)
    return (gcn or "unknown").split(":")[0]
