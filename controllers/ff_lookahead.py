from . import BaseController
import numpy as np
import os, json

_g = json.loads(os.environ.get("CTRL_GAINS", "{}"))
P         = _g.get("P", 0.150152828856852)
I         = _g.get("I", 0.1707808681772391)
D         = _g.get("D", 0.04292574169292385)
FF_GAIN   = _g.get("FF_GAIN", 0.20303418463575962)
LOOKAHEAD = int(_g.get("LOOKAHEAD", 2))
I_CLIP    = _g.get("I_CLIP", 5.0)


class Controller(BaseController):
  """PID + trend feedforward, gains tuned via CMA-ES. Gains overridable via CTRL_GAINS env (JSON)."""
  def __init__(self):
    self.error_integral = 0.0
    self.prev_error = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = target_lataccel - current_lataccel
    self.error_integral += error
    self.error_integral = np.clip(self.error_integral, -I_CLIP, I_CLIP)
    error_diff = error - self.prev_error
    self.prev_error = error
    fb = P * error + I * self.error_integral + D * error_diff

    fp_lat = future_plan.lataccel
    if len(fp_lat) > LOOKAHEAD:
      trend = fp_lat[LOOKAHEAD] - target_lataccel
    else:
      trend = 0.0
    ff = FF_GAIN * trend

    return fb + ff
