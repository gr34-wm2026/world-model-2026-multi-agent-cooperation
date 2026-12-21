# Copyright 2020 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Two-player Commons Harvest substrate from Ríos et al. (2023)."""

from os.path import relpath
from pathlib import Path
from typing import Any

from meltingpot import substrate
from meltingpot.utils.substrates import colors, shapes, specs
from ml_collections import config_dict
import numpy as np

NUM_PLAYERS = 2
EPISODE_LENGTH = 1000
SPRITE_SIZE = 8
APPLE_RESPAWN_RADIUS = 2.0
REGROWTH_PROBABILITIES = (0.0, 0.0025, 0.005, 0.025)
PLAYER_ROLES = ("default",) * NUM_PLAYERS
LEVEL_DIRECTORY = Path(__file__).resolve().parent / "levels"

ASCII_MAP = """
WWWWWWWWWWWWWWWWW
W       P       W
W P          P  W
W       A       W
W      AAA      W
W     AAAAA     W
W      AAA      W
W       A       W
W               W
W P           P W
W       P       W
WWWWWWWWWWWWWWWWW
"""

# `prefab` determines which prefab game object to use for each `char` in the
# ascii map.
CHAR_PREFAB_MAP = {
    "P": "spawn_point",
    "W": "wall",
    "A": "apple",
}

_COMPASS = ["N", "E", "S", "W"]

# Original sprites keep the visual observations used in the experiment.
WALL_SPRITE = """
&&&&##&&&&&&&&&&
&@@@##@@@@@@@@@@
****##**********
****##**********
################
################
&&&@@@@@@@##@@&&
&&@@@@@@@@##@@@&
**********##****
**********##****
################
################
****##**********
****##**********
@@@@##@@@@@@@@@@
&&&&##@@@@@@@@@@
"""

APPLE_SPRITE = """
xxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxx
xxxxxxxxx##xxxxx
xxxxxxxx##xxxxxx
xxxxxx@##@xxxxxx
xxxxx@@@@@@xxxxx
xxx&&&&&&&&&&xxx
xxx&*&&&&&&&&xxx
xxx&***&&&&&&xxx
xxx**********xxx
xxxxx******xxxxx
xxxxxxx***xxxxxx
xxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxx
"""

WALL = {
    "name": "wall",
    "components": [
        {
            "component": "StateManager",
            "kwargs": {
                "initialState": "wall",
                "stateConfigs": [{
                    "state": "wall",
                    "layer": "upperPhysical",
                    "sprite": "Wall",
                }],
            }
        },
        {
            "component": "Transform",
            "kwargs": {
                "position": (0, 0),
                "orientation": "N"
            }
        },
        {
            "component": "Appearance",
            "kwargs": {
                "renderMode": "ascii_shape",
                "spriteNames": ["Wall"],
                "spriteShapes": [WALL_SPRITE],
                "palettes": [{"*": (95, 95, 95, 255),
                              "&": (100, 100, 100, 255),
                              "@": (109, 109, 109, 255),
                              "#": (152, 152, 152, 255)}],
                "noRotates": [False]
            }
        },
        {
            "component": "BeamBlocker",
            "kwargs": {
                "beamType": "zapHit"
            }
        },
    ]
}

SPAWN_POINT = {
    "name": "spawnPoint",
    "components": [
        {
            "component": "StateManager",
            "kwargs": {
                "initialState": "spawnPoint",
                "stateConfigs": [{
                    "state": "spawnPoint",
                    "layer": "alternateLogic",
                    "groups": ["spawnPoints"]
                }],
            }
        },
        {
            "component": "Transform",
            "kwargs": {
                "position": (0, 0),
                "orientation": "N"
            }
        },
    ]
}

# Primitive action components.
# pylint: disable=bad-whitespace
# pyformat: disable
NOOP = {"move": 0, "turn": 0, "fireZap": 0}
FORWARD = {"move": 1, "turn": 0, "fireZap": 0}
STEP_RIGHT = {"move": 2, "turn": 0, "fireZap": 0}
BACKWARD = {"move": 3, "turn": 0, "fireZap": 0}
STEP_LEFT = {"move": 4, "turn": 0, "fireZap": 0}
TURN_LEFT = {"move": 0, "turn": -1, "fireZap": 0}
TURN_RIGHT = {"move": 0, "turn": 1, "fireZap": 0}
FIRE_ZAP = {"move": 0, "turn": 0, "fireZap": 1}
# pyformat: enable
# pylint: enable=bad-whitespace

ACTION_SET = (
    NOOP,
    FORWARD,
    BACKWARD,
    STEP_LEFT,
    STEP_RIGHT,
    TURN_LEFT,
    TURN_RIGHT,
    FIRE_ZAP,
)

TARGET_SPRITE_SELF = {
    "name": "Self",
    "shape": shapes.CUTE_AVATAR,
    "palette": shapes.get_palette((50, 100, 200)),
    "noRotate": True,
}


def create_scene(num_players):
    """Create the scene and its global consumption and zap observations."""
    scene = {
        "name": "scene",
        "components": [
            {
                "component": "StateManager",
                "kwargs": {
                    "initialState": "scene",
                    "stateConfigs": [{
                        "state": "scene",
                    }],
                }
            },
            {
                "component": "Transform",
                "kwargs": {
                    "position": (0, 0),
                    "orientation": "N"
                },
            },
            {
                "component": "Neighborhoods",
                "kwargs": {}
            },
            {
                "component": "GlobalAppleTracker",
                "kwargs": {
                    "numPlayers": num_players,
                }
            },
            {
                "component": "GlobalMetricHolder",
                "kwargs": {
                    "metrics": [
                        {"type": "tensor.Int32Tensor",
                         "shape": (num_players, num_players),
                         "variable": "playerZapMatrix"},
                    ]
                }
            },
            {
                "component": "GlobalMetricReporter",
                "kwargs": {
                    "metrics": [
                        {"name": "CONSUMPTION_BY_PLAYER",
                         "type": "tensor.Int32Tensor",
                         "shape": (num_players,),
                         "component": "GlobalAppleTracker",
                         "variable": "consumptionByPlayer"},
                        {"name": "WHO_ZAPPED_WHO",
                         "type": "tensor.Int32Tensor",
                         "shape": (num_players, num_players),
                         "component": "GlobalMetricHolder",
                         "variable": "playerZapMatrix"},
                    ]
                }
            },
        ]
    }

    return scene


def create_apple_prefab(regrowth_radius, regrowth_probabilities):
    """Creates the apple prefab with the provided settings."""
    growth_rate_states = [
        {
            "state": "apple",
            "layer": "lowerPhysical",
            "sprite": "Apple",
            "groups": ["apples"]
        },
        {
            "state": "appleWait",
            "layer": "logic",
            "sprite": "AppleWait",
        },
    ]
    # Enumerate all possible states for a potential apple. There is one state for
    # each regrowth rate i.e., number of nearby apples.
    upper_bound_possible_neighbors = np.floor(np.pi * regrowth_radius ** 2 + 1) + 1
    for i in range(int(upper_bound_possible_neighbors)):
        growth_rate_states.append(dict(state="appleWait_{}".format(i),
                                       layer="logic",
                                       groups=["waits_{}".format(i)],
                                       sprite="AppleWait"))

    apple_prefab = {
        "name": "apple",
        "components": [
            {
                "component": "StateManager",
                "kwargs": {
                    "initialState": "apple",
                    "stateConfigs": growth_rate_states,
                }
            },
            {
                "component": "Transform",
                "kwargs": {
                    "position": (0, 0),
                    "orientation": "N"
                }
            },
            {
                "component": "Appearance",
                "kwargs": {
                    "renderMode": "ascii_shape",
                    "spriteNames": ["Apple", "AppleWait"],
                    "spriteShapes": [APPLE_SPRITE, APPLE_SPRITE],
                    "palettes": [{"*": (102, 255, 0, 255),
                                  "@": (230, 255, 0, 255),
                                  "&": (117, 255, 26, 255),
                                  "#": (255, 153, 0, 255),
                                  "x": (0, 0, 0, 0)},
                                 {"*": (102, 255, 0, 25),
                                  "@": (230, 255, 0, 25),
                                  "&": (117, 255, 26, 25),
                                  "#": (255, 153, 0, 25),
                                  "x": (0, 0, 0, 0)}],
                    "noRotates": [False, False]
                }
            },
            {
                "component": "Edible",
                "kwargs": {
                    "liveState": "apple",
                    "waitState": "appleWait",
                    "rewardForEating": 1.0,
                }
            },
            {
                "component": "DensityRegrow",
                "kwargs": {
                    "liveState": "apple",
                    "waitState": "appleWait",
                    "radius": regrowth_radius,
                    "regrowthProbabilities": regrowth_probabilities,
                }
            },
        ]
    }

    return apple_prefab


def create_prefabs(regrowth_radius, regrowth_probabilities):
    """Returns a dictionary mapping names to template game objects."""
    prefabs = {
        "wall": WALL,
        "spawn_point": SPAWN_POINT,
    }
    prefabs["apple"] = create_apple_prefab(
        regrowth_radius=regrowth_radius,
        regrowth_probabilities=regrowth_probabilities)
    return prefabs


def create_avatar_object(player_idx: int,
                         target_sprite_self: dict[str, Any],
                         beam_length: int,
                         beam_radius: int) -> dict[str, Any]:
    """Create an avatar object that always sees itself as blue."""
    # Lua is 1-indexed.
    lua_index = player_idx + 1

    # Setup the self vs other sprite mapping.
    source_sprite_self = "Avatar" + str(lua_index)
    custom_sprite_map = {source_sprite_self: target_sprite_self["name"]}

    live_state_name = "player{}".format(lua_index)
    avatar_object = {
        "name": "avatar",
        "components": [
            {
                "component": "StateManager",
                "kwargs": {
                    "initialState": live_state_name,
                    "stateConfigs": [
                        {"state": live_state_name,
                         "layer": "upperPhysical",
                         "sprite": source_sprite_self,
                         "contact": "avatar",
                         "groups": ["players"]},

                        {"state": "playerWait",
                         "groups": ["playerWaits"]},
                    ]
                }
            },
            {
                "component": "Transform",
                "kwargs": {
                    "position": (0, 0),
                    "orientation": "N"
                }
            },
            {
                "component": "Appearance",
                "kwargs": {
                    "renderMode": "ascii_shape",
                    "spriteNames": [source_sprite_self],
                    "spriteShapes": [shapes.CUTE_AVATAR],
                    "palettes": [shapes.get_palette(colors.palette[player_idx])],
                    "noRotates": [True]
                }
            },
            {
                "component": "AdditionalSprites",
                "kwargs": {
                    "renderMode": "ascii_shape",
                    "customSpriteNames": [target_sprite_self["name"]],
                    "customSpriteShapes": [target_sprite_self["shape"]],
                    "customPalettes": [target_sprite_self["palette"]],
                    "customNoRotates": [target_sprite_self["noRotate"]],
                }
            },
            {
                "component": "Avatar",
                "kwargs": {
                    "index": lua_index,
                    "aliveState": live_state_name,
                    "waitState": "playerWait",
                    "speed": 1.0,
                    "spawnGroup": "spawnPoints",
                    "actionOrder": ["move", "turn", "fireZap"],
                    "actionSpec": {
                        "move": {"default": 0, "min": 0, "max": len(_COMPASS)},
                        "turn": {"default": 0, "min": -1, "max": 1},
                        "fireZap": {"default": 0, "min": 0, "max": 1},
                    },
                    "view": {
                        "left": 5,
                        "right": 5,
                        "forward": 9,
                        "backward": 1,
                        "centered": False
                    },
                    "spriteMap": custom_sprite_map,
                }
            },
            {
                "component": "Zapper",
                "kwargs": {
                    "cooldownTime": 2,
                    "beamLength": beam_length,
                    "beamRadius": beam_radius,
                    "framesTillRespawn": 25,
                    "penaltyForBeingZapped": 0,
                    "rewardForZapping": 0,
                }
            },
            {
                "component": "ReadyToShootObservation",
            },
            {
                "component": "LocationObserver",
                "kwargs": {
                    "objectIsAvatar": True,
                    "alsoReportOrientation": True
                }
            },
        ]
    }
    return avatar_object


def create_avatar_objects(num_players, beam_length, beam_radius):
    """Returns list of avatar objects of length 'num_players'."""
    avatar_objects = []
    for player_idx in range(0, num_players):
        game_object = create_avatar_object(player_idx, TARGET_SPRITE_SELF, beam_length, beam_radius)
        avatar_objects.append(game_object)

    return avatar_objects


def build_lab2d_settings(*, roles, config):
    """Build settings for the fixed two-player map."""
    if tuple(roles) != config.default_player_roles:
        raise ValueError("Commons Harvest requires exactly two default players")
    # Lab2D prepends the Melting Pot installation root when opening the level.
    meltingpot_root = Path(substrate.__file__).parent.parent
    return {
        "levelName": "commons_harvest_uniandes",
        "levelDirectory": relpath(LEVEL_DIRECTORY, meltingpot_root),
        "numPlayers": len(roles),
        "maxEpisodeLengthFrames": config.episode_length,
        "spriteSize": SPRITE_SIZE,
        "simulation": {
            "map": ASCII_MAP,
            "gameObjects": create_avatar_objects(len(roles), beam_length=3, beam_radius=1),
            "prefabs": create_prefabs(
                APPLE_RESPAWN_RADIUS,
                [config.zero_neighbor_prob] + [
                    p * config.regrowth_scale for p in REGROWTH_PROBABILITIES[1:]
                ],
            ),
            "charPrefabMap": CHAR_PREFAB_MAP,
            "scene": create_scene(len(roles)),
        },
    }


def get_config():
    config = config_dict.ConfigDict()
    config.episode_length = EPISODE_LENGTH
    config.regrowth_scale = 1.0
    config.zero_neighbor_prob = REGROWTH_PROBABILITIES[0]
    config.lab2d_settings_builder = build_lab2d_settings
    config.default_player_roles = PLAYER_ROLES
    config.valid_roles = frozenset(PLAYER_ROLES)
    # Action set configuration.
    config.action_set = ACTION_SET
    # Observation format configuration.
    config.individual_observation_names = [
        "RGB",
        "READY_TO_SHOOT",
        "POSITION",
        "ORIENTATION",
    ]
    config.global_observation_names = [
        "WORLD.RGB",
        "WORLD.WHO_ZAPPED_WHO",
        "WORLD.CONSUMPTION_BY_PLAYER",
        "WORLD.APPLES_REMAINING",
    ]

    # The specs of the environment (from a single-agent perspective).
    config.action_spec = specs.action(len(ACTION_SET))
    config.timestep_spec = specs.timestep({
        "RGB": specs.OBSERVATION["RGB"],
        "READY_TO_SHOOT": specs.OBSERVATION["READY_TO_SHOOT"],
        "POSITION": specs.OBSERVATION["POSITION"],
        "ORIENTATION": specs.OBSERVATION["ORIENTATION"],
        "WORLD.RGB": specs.rgb(96, 136),
        "WORLD.WHO_ZAPPED_WHO": specs.int32(NUM_PLAYERS, NUM_PLAYERS),
        "WORLD.CONSUMPTION_BY_PLAYER": specs.int32(NUM_PLAYERS),
        "WORLD.APPLES_REMAINING": specs.int32(),
    })

    return config


def make_env(*, episode_length=EPISODE_LENGTH, regrowth_scale=1.0,
             zero_neighbor_prob=REGROWTH_PROBABILITIES[0]):
    """Return a Melting Pot environment with two discrete-action players."""
    if episode_length < 1:
        raise ValueError("episode_length must be positive")
    if not 0 <= regrowth_scale <= 1 / max(REGROWTH_PROBABILITIES):
        raise ValueError("scaled regrowth probabilities must be between zero and one")
    if not 0 <= zero_neighbor_prob <= 1:
        raise ValueError("zero_neighbor_prob must be between zero and one")
    config = get_config()
    config.zero_neighbor_prob = float(zero_neighbor_prob)
    config.regrowth_scale = float(regrowth_scale)
    config.episode_length = episode_length
    return substrate.build_from_config(config, roles=PLAYER_ROLES)
