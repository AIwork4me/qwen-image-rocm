// QIR-A7-FA2 build compatibility: upstream CCCL main cub queries function-like
// feature macros that the ROCm-10.2 hipccl cuda/__cccl_config does not define.
// Force-include shim (build config only; no competitor source modified).
#pragma once
#ifndef QIR_FA2_CCCL_COMPAT
#define QIR_FA2_CCCL_COMPAT
#ifndef _CCCL_HAS_CDP
#define _CCCL_HAS_CDP(...) 0
#endif
#ifndef _CCCL_HOSTJIT
#define _CCCL_HOSTJIT(...) 0
#endif
#endif
