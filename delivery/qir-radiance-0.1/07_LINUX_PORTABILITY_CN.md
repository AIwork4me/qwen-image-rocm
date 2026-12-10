# 原生 Linux 可移植性

- Radiance 官方要求 Linux + ROCm 10.1/7.2；本机只有 Windows。
- WSL2：未安装；`wsl --install` 需要管理员权限并重启；当前会话无管理员权限，故不可执行。
- 原生 Linux 主机：本机无双系统分区，无第二台可用 Linux 机器。
- gfx1100 代码对象可由 Linux ROCm 10.1/7.2 编译；但即使编译成功，`libr3d` 仍缺 17 个图像算子。
- 结论：`NATIVE_LINUX_QUALIFICATION_PENDING`；在补齐算子前，Linux 也不是 gfx1100 的充分条件。
