from . import BaseController
import numpy as np
import os, json

_g = json.loads(os.environ.get("CTRL_GAINS", "{}"))
P         = _g.get("P", 0.1640969288620002)
I         = _g.get("I", 0.15818918851537836)
D         = _g.get("D", 0.028034078728822458)
FF_GAIN   = _g.get("FF_GAIN", 0.1801805424310961)
LOOKAHEAD = int(_g.get("LOOKAHEAD", 2))
I_CLIP    = _g.get("I_CLIP", 5.0)


class Controller(BaseController):
  """PID + trend feedforward, gains tuned via CMA-ES (total_cost 81.4 on 100 segs vs 84.9 PID baseline)."""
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
