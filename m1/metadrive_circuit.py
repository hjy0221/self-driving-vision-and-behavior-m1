"""A connected, bidirectional MetaDrive circuit shared by the book labs."""

from math import cos, pi, sin

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.lane.circular_lane import CircularLane
from metadrive.component.lane.straight_lane import StraightLane
from metadrive.component.map.pg_map import PGMap
from metadrive.component.pg_space import ParameterSpace
from metadrive.component.pgblock.create_pg_block_utils import CreateAdverseRoad, CreateRoadFrom
from metadrive.component.pgblock.first_block import FirstPGBlock
from metadrive.component.pgblock.pg_block import PGBlock
from metadrive.component.road_network import Road
from metadrive.manager.pg_map_manager import PGMapManager
from metadrive.manager.traffic_manager import PGTrafficManager

from m1.Chapter10.metadrive_pid import RoutePID, reference


WIDTH = 3.5
LANES = 3
APPROACH = 65.0
LONG = 140.0
SHORT = 73.0
CORNER = 29.0
CHICANE = 0.43
CHICANE_RADIUS = 37.0
REMAINDER = (LONG - 4 * CHICANE_RADIUS * sin(CHICANE)) / 2
# Positive length is straight. The optional signed angle is an arc.
SECTIONS = (
    (LONG - APPROACH, 0), (CORNER, pi / 2), (SHORT, 0), (CORNER, pi / 2),
    (REMAINDER, 0), (CHICANE_RADIUS, CHICANE), (CHICANE_RADIUS, -CHICANE),
    (CHICANE_RADIUS, -CHICANE), (CHICANE_RADIUS, CHICANE), (REMAINDER, 0),
    (CORNER, pi / 2), (SHORT, 0), (CORNER, pi / 2),
)
NODES = (
    FirstPGBlock.NODE_1, FirstPGBlock.NODE_2, FirstPGBlock.NODE_3,
    *(f"1L0_{index}_" for index in range(len(SECTIONS) - 1)),
)


class CircuitBlock(PGBlock):
    ID = "L"
    SOCKET_NUM = 1
    PARAMETER_SPACE = ParameterSpace({})

    def _try_plug_into_previous_block(self):
        position = np.asarray(self.positive_basic_lane.end)
        heading = 0.0
        circuit = (*NODES, NODES[0])
        for (start, end), (length, sweep) in zip(zip(circuit[2:], circuit[3:]), SECTIONS):
            forward = np.array([cos(heading), sin(heading)])
            if sweep:
                left = np.array([-forward[1], forward[0]])
                direction = np.sign(sweep)
                lane = CircularLane(
                    position + direction * length * left, length, heading - direction * pi / 2,
                    abs(sweep), clockwise=sweep < 0, width=WIDTH, speed_limit=24,
                )
            else:
                lane = StraightLane(position, position + length * forward, WIDTH, speed_limit=35)
            road = Road(start, end)
            CreateRoadFrom(lane, LANES, road, self.block_network, self._global_network,
                           ignore_intersection_checking=True)
            CreateAdverseRoad(road, self.block_network, self._global_network,
                              ignore_intersection_checking=True)
            position = np.asarray(lane.end)
            heading += sweep
        if np.linalg.norm(position) > 1e-6:
            raise ValueError(f"Circuit does not close at the spawn approach: {position}")
        self.add_sockets(self.create_socket_from_positive_road(road))
        return True


class CircuitMap(PGMap):
    def _generate(self):
        engine = self.engine
        first = FirstPGBlock(
            self.road_network, WIDTH, LANES, engine.worldNP, engine.physics_world,
            length=APPROACH, ignore_intersection_checking=True,
        )
        loop = CircuitBlock(1, first.get_socket(0), self.road_network, 0,
                            ignore_intersection_checking=True)
        loop.construct_block(engine.worldNP, engine.physics_world, no_same_node=False)
        self.blocks.extend([first, loop])
        self.road_network.after_init()
        for direction in (1, -1):
            roads = circuit_roads(direction)
            for road, following in zip(roads, (*roads[1:], roads[0])):
                for lane, next_lane in zip(road.get_lanes(self.road_network), following.get_lanes(self.road_network)):
                    if np.linalg.norm(np.asarray(lane.end) - np.asarray(next_lane.start)) > 1e-5:
                        raise ValueError(f"Lane endpoints do not join: {road} -> {following}")


class CircuitMapManager(PGMapManager):
    def reset(self):
        map_config = self.engine.global_config["map_config"].copy()
        self.load_map(self.spawn_object(CircuitMap, map_config=map_config, random_seed=None))


class CircuitEnv(MetaDriveEnv):
    def setup_engine(self):
        super().setup_engine()
        self.engine.update_manager("map_manager", CircuitMapManager())
        self.engine.update_manager("traffic_manager", CircuitTraffic())

    @staticmethod
    def _is_arrive_destination(vehicle):
        return False


def circuit_roads(direction=1):
    roads = tuple(Road(start, end) for start, end in zip(NODES, (*NODES[1:], NODES[0])))
    return roads if direction == 1 else tuple(-road for road in reversed(roads))


def update_route(vehicle, roads):
    road_index = next(
        (index for index, road in enumerate(roads) if vehicle.lane_index[:2] == (road.start_node, road.end_node)),
        None,
    )
    if road_index is None:
        raise RuntimeError(f"Vehicle departed its circuit route: {vehicle.lane_index}")
    if len(vehicle.navigation.next_ref_lanes or []) == 0:
        destination = roads[(road_index + 3) % len(roads)].end_node
        vehicle.navigation.set_route(vehicle.lane_index, destination)
    return road_index


class CircuitTraffic(PGTrafficManager):
    """Physics-driven traffic stays in its lane across each lap."""

    def reset(self):
        self.drivers = {}
        self._traffic_vehicles = []
        if not self.density:
            return
        self.paths = {direction: circuit_roads(direction) for direction in (1, -1)}
        self.distance = {}
        self.targets = {}
        network = self.current_map.road_network
        dt = self.engine.global_config["physics_world_step_size"] * self.engine.global_config["decision_repeat"]
        groups = ((1, 0, 5), (1, 1, 7), (-1, 0, 6), (-1, 1, 6), (-1, 2, 6))
        for direction, lane_number, count in groups:
            roads = self.paths[direction]
            lanes = [road.get_lanes(network)[lane_number] for road in roads]
            boundaries = np.r_[0, np.cumsum([lane.length for lane in lanes])]
            self.distance[direction, lane_number] = boundaries
            amount = max(1, round(count * self.density / 0.20))
            spacing = boundaries[-1] / amount
            offset = 0.65 * spacing if direction == 1 and lane_number == 0 else 0.30 * spacing
            group_speed = 18 if direction == 1 and lane_number == 0 else 17 + lane_number * 2
            for slot in range(amount):
                at = slot * spacing + offset
                index = np.searchsorted(boundaries, at, side="right") - 1
                v = self.spawn_object(
                    self.random_vehicle_type(), vehicle_config={
                        "spawn_lane_index": lanes[index].index,
                        "spawn_longitude": float(at - boundaries[index]),
                        "destination": roads[(index + 3) % len(roads)].end_node,
                    },
                )
                self._traffic_vehicles.append(v)
                self.drivers[v.id] = (direction, RoutePID(dt))
                self.targets[v.id] = group_speed + float(self.np_random.uniform(-0.8, 0.8))

    def forward_positions(self, vehicles):
        entries = []
        for vehicle, direction in vehicles:
            index = update_route(vehicle, self.paths[direction])
            lane_number = vehicle.lane_index[-1]
            boundaries = self.distance[direction, lane_number]
            longitudinal, _ = vehicle.lane.local_coordinates(vehicle.position)
            progress = (boundaries[index] + longitudinal) % boundaries[-1]
            entries.append((vehicle, direction, lane_number, progress, boundaries[-1]))
        return entries

    @staticmethod
    def gap(entry, entries):
        vehicle, direction, lane, at, length = entry
        return min(
            ((other_at - at) % length for other, other_direction, other_lane, other_at, _ in entries
             if other is not vehicle and direction == other_direction and lane == other_lane),
            default=length,
        )

    def before_step(self):
        if not self._traffic_vehicles:
            return {}
        ego = next(iter(self.engine.agent_manager.active_agents.values()))
        entries = self.forward_positions(
            [(ego, 1)] + [(vehicle, self.drivers[vehicle.id][0]) for vehicle in self._traffic_vehicles],
        )
        self.ego_gap = self.gap(entries[0], entries)
        for entry in entries[1:]:
            vehicle = entry[0]
            _, controller = self.drivers[vehicle.id]
            desired = min(self.targets[vehicle.id], max(0, self.gap(entry, entries) - 9))
            point, _, speed_limit = reference(vehicle, lookahead=6)
            vehicle.before_step(controller.step(vehicle, controller.target_speed(desired, speed_limit), point))
        return {}

    def after_step(self, *args, **kwargs):
        for vehicle in self._traffic_vehicles:
            vehicle.after_step()
        return {}
