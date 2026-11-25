"""AMD GPUs via AMD SMI (the amdsmi Python bindings shipped with ROCm).

STUB: open() always reports the backend unavailable, so "auto" falls through
it. To implement it, map amdsmi onto the shared metric names and units in
metrics.py. Likely sources, from amdsmi 7.0 (check the units before
relying on them):

  energy_mj       amdsmi_get_energy_count: energy_accumulator *
                  counter_resolution is in microjoules; it also returns the
                  driver's own timestamp for the reading
  power_mw        amdsmi_get_power_info: average_socket_power or
                  current_socket_power (watts)
  util_gpu_pct    amdsmi_get_gpu_activity: gfx_activity
  util_mem_pct    amdsmi_get_gpu_activity: umc_activity
  mem_used_bytes  amdsmi_get_gpu_memory_usage(handle, AmdSmiMemoryType.VRAM)
  clock_sm_mhz    amdsmi_get_clock_info(handle, AmdSmiClkType.GFX)["clk"]
  clock_mem_mhz   amdsmi_get_clock_info(handle, AmdSmiClkType.MEM)["clk"]
  temp_gpu_c      amdsmi_get_temp_metric(handle, AmdSmiTemperatureType.HOTSPOT,
                  AmdSmiTemperatureMetric.CURRENT)
  temp_mem_c      as above with AmdSmiTemperatureType.VRAM

amdsmi_get_gpu_metrics_info returns most of these in a single call and may be
the cheaper basis for read(). Device discovery is amdsmi_init() then
amdsmi_get_processor_handles(); amdsmi_get_gpu_device_uuid and
amdsmi_get_gpu_asic_info describe each device.
"""

from __future__ import annotations

from .base import Backend, BackendUnavailable


class AmdSmiBackend(Backend):
    name = "amdsmi"

    def open(self) -> None:
        raise BackendUnavailable("the amdsmi backend is a stub and not implemented yet")
