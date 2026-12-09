
from .episode_steps import TrainingEpisodeStepsMetricsDocument
from .objects import TrainingEpisodeStepMetrics

import csv as _csv
import os as _os
import enum as _enum
import typing as _typing
import pathlib as _pathlib

class TrainingEpisodeFile(TrainingEpisodeStepsMetricsDocument):

    class Header(_enum.Enum):
        EPISODE_ID = 'episode_id'
        COURSE = 'course'
        DIRECTION = 'direction'

        OBS_TRACTOR_HEADING_ERR = 'obs_tractor_heading_err'
        OBS_TRAILER_HEADING_ERR = 'obs_trailer_heading_err'
        OBS_TRAILER_LAT_ERR = 'obs_trailer_lat_err'
        OBS_HITCH = 'obs_hitch'
        OBS_STEERING = 'obs_steering'
        OBS_VELOCITY = 'obs_velocity'

        OBS_PREVIEW_X1 = 'obs_preview_x1'
        OBS_PREVIEW_Y1 = 'obs_preview_y1'
        OBS_PREVIEW_X2 = 'obs_preview_x2'
        OBS_PREVIEW_Y2 = 'obs_preview_y2'
        OBS_PREVIEW_X3 = 'obs_preview_x3'
        OBS_PREVIEW_Y3 = 'obs_preview_y3'

        OBS_GOAL_X = 'obs_goal_x'
        OBS_GOAL_Y = 'obs_goal_y'
        OBS_GOAL_HEADING = 'obs_goal_heading'

        ACTION_STEER = 'action_steer'
        REWARD = 'reward'

        NEXT_OBS_TRACTOR_HEADING_ERR = 'next_obs_tractor_heading_err'
        NEXT_OBS_TRAILER_HEADING_ERR = 'next_obs_trailer_heading_err'
        NEXT_OBS_TRAILER_LAT_ERR = 'next_obs_trailer_lat_err'
        NEXT_OBS_HITCH = 'next_obs_hitch'
        NEXT_OBS_STEERING = 'next_obs_steering'
        NEXT_OBS_VELOCITY = 'next_obs_velocity'

        NEXT_OBS_PREVIEW_X1 = 'next_obs_preview_x1'
        NEXT_OBS_PREVIEW_Y1 = 'next_obs_preview_y1'
        NEXT_OBS_PREVIEW_X2 = 'next_obs_preview_x2'
        NEXT_OBS_PREVIEW_Y2 = 'next_obs_preview_y2'
        NEXT_OBS_PREVIEW_X3 = 'next_obs_preview_x3'
        NEXT_OBS_PREVIEW_Y3 = 'next_obs_preview_y3'

        NEXT_OBS_GOAL_X = 'next_obs_goal_x'
        NEXT_OBS_GOAL_Y = 'next_obs_goal_y'
        NEXT_OBS_GOAL_HEADING = 'next_obs_goal_heading'

        TERMINATED = 'terminated'
        TRUNCATED = 'truncated'
        SUCCESS = 'success'

    _ALL_HEADERS = list(Header)

    def __init__(self, training_name: str, episode_id: int, path: _pathlib.Path) -> None:
        super().__init__(training_name, episode_id)

        self.__path = path

        if _os.path.exists(path):
            self.__load()
        else:
            self.__create_file()

    def __load(self) -> None:
        with open(self.__path, 'r', encoding='utf-8', newline='') as file:
            reader = _csv.DictReader(file, delimiter=';')

            headers = reader.fieldnames

            if headers is None:
                raise ValueError("Missing CSV headers in provided file")

            expected_headers = [header.value for header in self._ALL_HEADERS]

            if headers != expected_headers:
                raise ValueError(
                    f"CSV headers do not correspond.\n"
                    f"Expected: {expected_headers}\n"
                    f"Received: {headers}"
                )

            for row in reader:
                super().add_row(self._csv_row_to_episode(row))

    def __create_file(self) -> None:
        with open(self.__path, 'w', encoding='utf-8', newline='') as file:
            writer = _csv.DictWriter(
                file,
                fieldnames=[header.value for header in self._ALL_HEADERS],
                delimiter=';'
            )
            writer.writeheader()

    @classmethod
    def _episode_to_csv_row(cls, episode: TrainingEpisodeStepMetrics) -> dict[str, _typing.Any]:

        return {
            header.value: getattr(episode, header.value)
            for header in cls._ALL_HEADERS
        }

    @classmethod
    def _csv_row_to_episode( cls, row: _typing.Mapping[str, _typing.Any]) -> TrainingEpisodeStepMetrics:

        int_fields = {
            cls.Header.EPISODE_ID.value,
        }

        bool_fields = {
            cls.Header.TERMINATED.value,
            cls.Header.TRUNCATED.value,
            cls.Header.SUCCESS.value,
        }

        converted_row = {}

        for header in cls._ALL_HEADERS:
            key = header.value
            value = row[key]

            if key in int_fields:
                converted_row[key] = int(value)

            elif key in bool_fields:
                converted_row[key] = value.strip().lower() in {
                    'true', '1', 'yes'
                }

            elif key in {
                cls.Header.COURSE.value,
                cls.Header.DIRECTION.value,
            }:
                converted_row[key] = value

            else:
                converted_row[key] = float(value)

        return TrainingEpisodeStepMetrics(**converted_row)

    def add_row(self, record: TrainingEpisodeStepMetrics) -> None:
        super().add_row(record)

        with open(self.__path, 'a', encoding='utf-8', newline='') as file:
            writer = _csv.DictWriter(
                file,
                fieldnames=[header.value for header in self._ALL_HEADERS],
                delimiter=';'
            )

            writer.writerow(self._episode_to_csv_row(record))
