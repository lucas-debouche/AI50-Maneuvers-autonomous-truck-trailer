import dataclasses as _dataclasses

@_dataclasses.dataclass(frozen=True)
class TrainingEpisodeStepMetrics:
    episode_id                      : int
    course                          : str
    direction                       : str
    
    obs_tractor_heading_err         : float
    obs_trailer_heading_err         : float
    obs_trailer_lat_err             : float
    obs_hitch                       : float
    obs_steering                    : float
    obs_velocity                    : float
    obs_preview_x1                  : float
    obs_preview_y1                  : float
    obs_preview_x2                  : float
    obs_preview_y2                  : float
    obs_preview_x3                  : float
    obs_preview_y3                  : float
    obs_goal_x                      : float
    obs_goal_y                      : float
    obs_goal_heading                : float
    
    action_steer                    : float
    reward                          : float
    
    next_obs_tractor_heading_err    : float
    next_obs_trailer_heading_err    : float
    next_obs_trailer_lat_err        : float
    next_obs_hitch                  : float
    next_obs_steering               : float
    next_obs_velocity               : float
    next_obs_preview_x1             : float
    next_obs_preview_y1             : float
    next_obs_preview_x2             : float
    next_obs_preview_y2             : float
    next_obs_preview_x3             : float
    next_obs_preview_y3             : float
    next_obs_goal_x                 : float
    next_obs_goal_y                 : float
    next_obs_goal_heading           : float
    
    terminated                      : bool
    truncated                       : bool
    success                         : bool



