from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Optional

import pygame

from agent_network import UDPAgentNetwork

WINDOW_WIDTH = 1_180
WINDOW_HEIGHT = 800
MAP_WIDTH = 840
HEADER_HEIGHT = 82
SIDEBAR_WIDTH = WINDOW_WIDTH - MAP_WIDTH
FPS = 60

ROBOT_RADIUS = 20
ROBOT_SPEED = 2.0
SAFETY_DISTANCE = 8

RRT_STEP_SIZE = 35
RRT_MAX_ITERATIONS = 5_000
RRT_GOAL_SAMPLE_RATE = 0.20
RRT_GOAL_THRESHOLD = 30

INCIDENT_RADIUS = 45
NEGOTIATION_INTERVAL = 15
REPLAN_COOLDOWN = 45
RETRY_INTERVAL = 90
PREDICTION_HORIZON = 150
COMMUNICATION_INTERVAL = 5
PEER_STALE_LIMIT = 90
YIELD_ACK_TIMEOUT = 24
MAX_YIELD_ATTEMPTS = 3
MAX_SHARED_WAYPOINTS = 256

GRID_SPACING = 40
COLLISION_SAMPLE_SPACING = 4

COLORS = {
    "background": (13, 18, 28),
    "map": (17, 25, 38),
    "grid": (30, 42, 59),
    "grid_major": (39, 53, 72),
    "header": (20, 29, 43),
    "panel": (22, 31, 46),
    "card": (29, 41, 59),
    "card_border": (49, 65, 86),
    "text": (229, 237, 247),
    "muted": (143, 160, 181),
    "accent": (76, 155, 255),
    "success": (74, 205, 143),
    "warning": (245, 178, 74),
    "danger": (242, 105, 105),
    "obstacle": (69, 79, 96),
    "obstacle_edge": (112, 129, 151),
    "moving_obstacle": (245, 177, 75),
    "moving_obstacle_dark": (112, 75, 31),
    "network": (105, 190, 255),
}

ROBOT_DEFINITIONS = [
    {"name": "Robot 1", "x": 550, "y": 230, "color": (91, 157, 255)},
    {"name": "Robot 2", "x": 350, "y": 730, "color": (62, 211, 190)},
    {"name": "Robot 3", "x": 620, "y": 380, "color": (255, 168, 76)},
    {"name": "Robot 4", "x": 170, "y": 560, "color": (245, 103, 130)},
]

INITIAL_OBSTACLES = [
    (720, 150, 60),
    (590, 630, 60),
    (80, 200, 60),
]

INITIAL_MOVING_OBSTACLES = [
    {"name": "D1", "x": 330.0, "y": 320.0, "radius": 22.0, "vx": 1.15, "vy": 0.0,
     "min_x": 230.0, "max_x": 600.0, "min_y": 320.0, "max_y": 320.0},
    {"name": "D2", "x": 470.0, "y": 540.0, "radius": 20.0, "vx": 0.0, "vy": -0.9,
     "min_x": 470.0, "max_x": 470.0, "min_y": 410.0, "max_y": 680.0},
]

Point = tuple[float, float]
Obstacle = tuple[float, float, float]

@dataclass
class Robot:
    """State and current plan for one simulated robot."""

    name: str
    x: float
    y: float
    color: tuple[int, int, int]
    priority: int
    goal: Optional[Point] = None
    path: list[Point] = field(default_factory=list)
    path_index: int = 1
    status: str = "IDLE"
    wait_age: int = 0
    cooldown: int = 0
    waiting_for_peer: bool = False
    # Each robot keeps its own peer cache and pending message exchanges.
    peer_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    inbox: list[dict[str, Any]] = field(default_factory=list)
    pending_yields: dict[str, dict[str, Any]] = field(default_factory=dict)
    seen_message_ids: set[str] = field(default_factory=set)
    last_received_sequences: dict[str, int] = field(default_factory=dict)
    message_sequence: int = 0
    last_state_broadcast: int = -COMMUNICATION_INTERVAL

    @property
    def position(self) -> Point:
        return self.x, self.y


@dataclass
class MovingObstacle:
    """A circular hazard that moves and bounces within a rectangular patrol area."""

    name: str
    x: float
    y: float
    radius: float
    vx: float
    vy: float
    min_x: float
    max_x: float
    min_y: float
    max_y: float


@dataclass
class RRTNode:
    """One point in the RRT tree, with its parent and estimated arrival time."""

    x: float
    y: float
    parent: Optional["RRTNode"] = None
    time: int = 0

    @property
    def position(self) -> Point:
        return self.x, self.y

def create_robots() -> list[Robot]:
    """Create a fresh fleet using the configured starting positions."""
    return [
        Robot(
            name=definition["name"],
            x=definition["x"],
            y=definition["y"],
            color=definition["color"],
            priority=index,
        )
        for index, definition in enumerate(ROBOT_DEFINITIONS)
    ]


robots = create_robots()
obstacles: list[Obstacle] = INITIAL_OBSTACLES.copy()
moving_obstacles: list[MovingObstacle] = [MovingObstacle(**item) for item in INITIAL_MOVING_OBSTACLES]
dynamic_obstacle_counter = len(moving_obstacles) + 1
agent_network = UDPAgentNetwork([robot.name for robot in robots])
selected_robot: Optional[Robot] = None
simulation_running = False
incident_mode = False
dynamic_obstacle_mode = False
global_frame = 0
status_message = "Select a robot, then click a destination on the map."
event_log: list[str] = []

pygame.init()
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Multi-Robot Coordination | RRT & Incident Recovery")
clock = pygame.time.Clock()

font_title = pygame.font.SysFont("segoeui", 22, bold=True)
font_body = pygame.font.SysFont("segoeui", 15)
font_small = pygame.font.SysFont("segoeui", 12)
font_tiny = pygame.font.SysFont("segoeui", 10)
font_button = pygame.font.SysFont("segoeui", 13, bold=True)

plan_button = pygame.Rect(315, 21, 112, 38)
start_button = pygame.Rect(435, 21, 112, 38)
incident_button = pygame.Rect(555, 21, 118, 38)
reset_button = pygame.Rect(681, 21, 96, 38)

def add_log(message: str) -> None:
    """Add a concise event to the on-screen activity feed."""
    event_log.append(message)
    del event_log[:-5]


def set_status(message: str) -> None:
    """Update the instruction/status line shown in the interface."""
    global status_message
    status_message = message


def distance_between(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def draw_text(
    surface: pygame.Surface,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = COLORS["text"],
    font: pygame.font.Font = font_body,
) -> None:
    surface.blit(font.render(text, True, color), position)

def make_agent_snapshot(robot: Robot) -> dict[str, Any]:
    """Serialize only the state an autonomous peer needs for prediction."""
    remaining_route = [robot.position]
    agent_status = "WAITING" if (robot.pending_yields or robot.waiting_for_peer) else robot.status
    if robot.path and agent_status not in {"IDLE", "WAITING", "BLOCKED", "REACHED"}:
        remaining_route.extend(robot.path[robot.path_index :])

    return {
        "position": [robot.x, robot.y],
        # A bounded route message stays comfortably below UDP datagram limits.
        # 256 waypoints is far beyond the configured 150-frame prediction range.
        "route": [[x, y] for x, y in remaining_route[:MAX_SHARED_WAYPOINTS]],
        "status": agent_status,
        "goal": list(robot.goal) if robot.goal is not None else None,
        "speed": ROBOT_SPEED,
        "priority": robot.priority,
        "wait_age": robot.wait_age,
        "frame": global_frame,
    }


def send_agent_message(
    sender: Robot,
    receiver_name: str,
    message_type: str,
    payload: dict[str, Any],
) -> bool:
    """Send a typed message directly from one robot's UDP endpoint to a peer."""
    sender.message_sequence += 1
    message = {
        "message_id": f"{sender.name}:{sender.message_sequence}",
        "sequence": sender.message_sequence,
        "sender": sender.name,
        "receiver": receiver_name,
        "type": message_type,
        "frame": global_frame,
        "payload": payload,
    }
    return agent_network.send(sender.name, receiver_name, message)


def broadcast_agent_state(robot: Robot) -> None:
    """Publish the robot's latest position, route, and priority to every peer."""
    snapshot = make_agent_snapshot(robot)
    for peer_name in agent_network.addresses:
        if peer_name != robot.name:
            send_agent_message(robot, peer_name, "TRAJECTORY_UPDATE", snapshot)
    robot.last_state_broadcast = global_frame


def publish_initial_agent_states() -> None:
    """Announce initial robot positions before the simulation starts moving."""
    for robot in robots:
        broadcast_agent_state(robot)


def process_network_messages() -> None:
    """Deliver received datagrams to the addressed robot and process its inbox."""
    by_name = {robot.name: robot for robot in robots}
    for receiver_name, message in agent_network.poll():
        recipient = by_name.get(receiver_name)
        if recipient is not None:
            recipient.inbox.append(message)

    for robot in robots:
        while robot.inbox:
            message = robot.inbox.pop(0)
            message_id = str(message.get("message_id", ""))
            if not message_id or message_id in robot.seen_message_ids:
                continue
            robot.seen_message_ids.add(message_id)
            if len(robot.seen_message_ids) > 500:
                robot.seen_message_ids.clear()
                robot.seen_message_ids.add(message_id)

            sender_name = str(message.get("sender", ""))
            message_type = message.get("type")
            payload = message.get("payload", {})
            if (
                not isinstance(payload, dict)
                or sender_name == robot.name
                or sender_name not in agent_network.addresses
            ):
                continue

            if message_type == "TRAJECTORY_UPDATE":
                try:
                    sequence = int(message.get("sequence", 0))
                except (TypeError, ValueError):
                    continue
                if sequence <= robot.last_received_sequences.get(sender_name, -1):
                    continue
                robot.last_received_sequences[sender_name] = sequence
                peer_snapshot = dict(payload)
                peer_snapshot["received_frame"] = global_frame
                peer_snapshot["sequence"] = sequence
                robot.peer_states[sender_name] = peer_snapshot

            elif message_type == "YIELD_REQUEST":
                # Accept only when this agent has higher right-of-way priority.
                conflict_id = str(payload.get("conflict_id", ""))
                requester_key = (
                    int(payload.get("wait_age", 0)),
                    -int(payload.get("priority", 0)),
                )
                own_key = (robot.wait_age, -robot.priority)
                accepted = own_key > requester_key
                send_agent_message(
                    robot,
                    sender_name,
                    "YIELD_ACK",
                    {"conflict_id": conflict_id, "accepted": accepted},
                )
                action = "accepted" if accepted else "rejected"
                add_log(f"{robot.name} {action} {sender_name}'s yield request")

            elif message_type == "YIELD_ACK":
                pending = robot.pending_yields.get(sender_name)
                conflict_id = str(payload.get("conflict_id", ""))
                if pending and pending.get("conflict_id") == conflict_id:
                    robot.pending_yields.pop(sender_name, None)
                    if payload.get("accepted", False) and robot.goal is not None:
                        robot.wait_age += 1
                        add_log(f"{robot.name} received right-of-way confirmation from {sender_name}")
                        replan_robot(robot)
                    elif robot.path:
                        robot.status = "READY"
                        add_log(f"{robot.name}: peer rejected the yield request; conflict will be rechecked")
                        broadcast_agent_state(robot)

            elif message_type == "INCIDENT_ALERT":
                add_log(f"{robot.name} received an incident alert from {sender_name}")


def retry_unacknowledged_yield_requests(robot: Robot) -> None:
    """Retry unacknowledged negotiation messages, then fail safely to WAITING."""
    for peer_name, pending in list(robot.pending_yields.items()):
        if global_frame - pending["sent_frame"] < YIELD_ACK_TIMEOUT:
            continue

        if pending["attempts"] >= MAX_YIELD_ATTEMPTS:
            robot.pending_yields.pop(peer_name, None)
            robot.status = "WAITING"
            robot.cooldown = REPLAN_COOLDOWN
            add_log(f"{robot.name}: no reply from {peer_name}; holding position")
            broadcast_agent_state(robot)
            continue

        pending["attempts"] += 1
        pending["sent_frame"] = global_frame
        send_agent_message(
            robot,
            peer_name,
            "YIELD_REQUEST",
            {
                "conflict_id": pending["conflict_id"],
                "retry": pending["attempts"],
                "priority": robot.priority,
                "wait_age": robot.wait_age,
            },
        )

def reflected_axis_position(
    position: float,
    velocity: float,
    minimum: float,
    maximum: float,
    future_frames: float,
) -> float:
    """Predict a bouncing obstacle along one axis without stepping the world."""
    span = maximum - minimum
    if span <= 1e-6 or abs(velocity) <= 1e-9:
        return minimum if span <= 1e-6 else position

    phase = (position - minimum + velocity * future_frames) % (2.0 * span)
    return minimum + phase if phase <= span else maximum - (phase - span)


def predict_moving_obstacle(obstacle: MovingObstacle, future_frames: float) -> Point:
    """Return a moving obstacle's predicted centre at a future simulation frame."""
    return (
        reflected_axis_position(obstacle.x, obstacle.vx, obstacle.min_x, obstacle.max_x, future_frames),
        reflected_axis_position(obstacle.y, obstacle.vy, obstacle.min_y, obstacle.max_y, future_frames),
    )


def update_moving_obstacles() -> None:
    """Advance moving hazards and reverse their velocity at patrol boundaries."""
    for obstacle in moving_obstacles:
        next_x = obstacle.x + obstacle.vx
        next_y = obstacle.y + obstacle.vy

        if next_x < obstacle.min_x:
            next_x = obstacle.min_x + (obstacle.min_x - next_x)
            obstacle.vx = abs(obstacle.vx)
        elif next_x > obstacle.max_x:
            next_x = obstacle.max_x - (next_x - obstacle.max_x)
            obstacle.vx = -abs(obstacle.vx)

        if next_y < obstacle.min_y:
            next_y = obstacle.min_y + (obstacle.min_y - next_y)
            obstacle.vy = abs(obstacle.vy)
        elif next_y > obstacle.max_y:
            next_y = obstacle.max_y - (next_y - obstacle.max_y)
            obstacle.vy = -abs(obstacle.vy)

        obstacle.x = clamp(next_x, obstacle.min_x, obstacle.max_x)
        obstacle.y = clamp(next_y, obstacle.min_y, obstacle.max_y)


def valid_at_time(x: float, y: float, future_frames: float) -> bool:
    """Check a robot centre against static geometry and predicted moving hazards."""
    if not valid_static(x, y):
        return False

    for obstacle in moving_obstacles:
        hazard_x, hazard_y = predict_moving_obstacle(obstacle, future_frames)
        clearance = obstacle.radius + ROBOT_RADIUS + SAFETY_DISTANCE
        if math.hypot(x - hazard_x, y - hazard_y) <= clearance:
            return False
    return True


def valid_static(x: float, y: float) -> bool:
    """Return True when a robot centre clears the map boundary and obstacles."""
    if x - ROBOT_RADIUS < 0 or x + ROBOT_RADIUS > MAP_WIDTH:
        return False
    if y - ROBOT_RADIUS < HEADER_HEIGHT or y + ROBOT_RADIUS > WINDOW_HEIGHT:
        return False

    for obstacle_x, obstacle_y, obstacle_radius in obstacles:
        clearance = obstacle_radius + ROBOT_RADIUS
        if math.hypot(x - obstacle_x, y - obstacle_y) <= clearance:
            return False

    return True


def predict_position(robot: Robot, future_frames: float) -> Point:
    """Estimate a robot's future position by following its current path.

    The model assumes constant speed and no acceleration. Robots that are
    waiting, blocked, or have no active path are treated as stationary.
    """
    if (
        not robot.path
        or robot.pending_yields
        or robot.status in {"IDLE", "WAITING", "BLOCKED", "REACHED"}
    ):
        return robot.position

    x, y = robot.position
    remaining_distance = max(0.0, future_frames) * ROBOT_SPEED
    index = robot.path_index

    while index < len(robot.path):
        target_x, target_y = robot.path[index]
        dx = target_x - x
        dy = target_y - y
        segment_length = math.hypot(dx, dy)

        if segment_length < 1e-6:
            x, y = target_x, target_y
            index += 1
            continue

        if remaining_distance <= segment_length:
            fraction = remaining_distance / segment_length
            return x + dx * fraction, y + dy * fraction

        remaining_distance -= segment_length
        x, y = target_x, target_y
        index += 1

    return x, y



def predict_peer_position(peer: dict[str, Any], future_frames: float) -> Point:
    """Predict a peer from the most recent route snapshot received over UDP."""
    position = peer.get("position", (0.0, 0.0))
    x, y = float(position[0]), float(position[1])
    route = peer.get("route", [])
    if peer.get("status") not in {"READY", "NEGOTIATING"} or len(route) < 2:
        return x, y

    remaining = max(0.0, future_frames) * float(peer.get("speed", ROBOT_SPEED))
    for waypoint in route[1:]:
        target_x, target_y = float(waypoint[0]), float(waypoint[1])
        dx, dy = target_x - x, target_y - y
        segment_length = math.hypot(dx, dy)
        if segment_length <= 1e-6:
            x, y = target_x, target_y
            continue
        if remaining <= segment_length:
            fraction = remaining / segment_length
            return x + dx * fraction, y + dy * fraction
        remaining -= segment_length
        x, y = target_x, target_y
    return x, y


def peer_mesh_ready(robot: Robot) -> bool:
    """Require a recent heartbeat from every peer before this robot moves."""
    for peer_name in agent_network.addresses:
        if peer_name == robot.name:
            continue
        snapshot = robot.peer_states.get(peer_name)
        if snapshot is None:
            return False
        age = global_frame - int(snapshot.get("received_frame", global_frame))
        if age > PEER_STALE_LIMIT:
            return False
    return True


def fresh_peer_states(robot: Robot) -> list[tuple[str, dict[str, Any]]]:
    """Return only peer snapshots that have not exceeded the stale-state limit."""
    fresh: list[tuple[str, dict[str, Any]]] = []
    for peer_name, snapshot in list(robot.peer_states.items()):
        age = global_frame - int(snapshot.get("received_frame", global_frame))
        if age > PEER_STALE_LIMIT:
            robot.peer_states.pop(peer_name, None)
        else:
            fresh.append((peer_name, snapshot))
    return fresh


def dynamic_edge_free(
    start: Point,
    end: Point,
    active_robot: Robot,
    start_time: int,
) -> bool:
    """Check a proposed RRT edge against obstacles and predicted robot motion."""
    edge_length = distance_between(start, end)
    duration = max(1, math.ceil(edge_length / ROBOT_SPEED))
    sample_count = max(
        1,
        math.ceil(edge_length / COLLISION_SAMPLE_SPACING),
        math.ceil(duration / 2),
    )
    minimum_separation = 2 * ROBOT_RADIUS + SAFETY_DISTANCE

    for sample_index in range(sample_count + 1):
        fraction = sample_index / sample_count
        sample_x = start[0] + (end[0] - start[0]) * fraction
        sample_y = start[1] + (end[1] - start[1]) * fraction

        future_time = start_time + duration * fraction
        if not valid_at_time(sample_x, sample_y, future_time):
            return False

        for _peer_name, peer_snapshot in fresh_peer_states(active_robot):
            snapshot_age = global_frame - int(peer_snapshot.get("received_frame", global_frame))
            peer_x, peer_y = predict_peer_position(peer_snapshot, snapshot_age + future_time)
            if math.hypot(sample_x - peer_x, sample_y - peer_y) <= minimum_separation:
                return False

    return True

def extract_path(node: RRTNode) -> list[Point]:
    """Walk back through parent links and return the path from start to goal."""
    path: list[Point] = []
    current: Optional[RRTNode] = node

    while current is not None:
        path.append(current.position)
        current = current.parent

    path.reverse()
    return path


def rrt(start: Point, goal: Point, active_robot: Robot) -> Optional[list[Point]]:
    """Build a time-aware RRT and return a path, or None if no path is found."""
    root = RRTNode(start[0], start[1])
    tree = [root]

    for _ in range(RRT_MAX_ITERATIONS):
        # Goal bias makes the search more likely to grow toward the destination.
        if random.random() < RRT_GOAL_SAMPLE_RATE:
            sample = goal
        else:
            sample = (
                random.uniform(ROBOT_RADIUS, MAP_WIDTH - ROBOT_RADIUS),
                random.uniform(
                    HEADER_HEIGHT + ROBOT_RADIUS,
                    WINDOW_HEIGHT - ROBOT_RADIUS,
                ),
            )

        nearest = min(tree, key=lambda node: distance_between(node.position, sample))
        dx = sample[0] - nearest.x
        dy = sample[1] - nearest.y
        sample_distance = math.hypot(dx, dy)

        if sample_distance < 1e-6:
            continue

        step_length = min(RRT_STEP_SIZE, sample_distance)
        new_position = (
            nearest.x + (dx / sample_distance) * step_length,
            nearest.y + (dy / sample_distance) * step_length,
        )
        edge_length = distance_between(nearest.position, new_position)
        arrival_time = nearest.time + math.ceil(edge_length / ROBOT_SPEED)

        if not dynamic_edge_free(
            nearest.position,
            new_position,
            active_robot,
            nearest.time,
        ):
            continue

        new_node = RRTNode(
            new_position[0],
            new_position[1],
            parent=nearest,
            time=arrival_time,
        )
        tree.append(new_node)
        goal_distance = distance_between(new_position, goal)
        if goal_distance <= RRT_GOAL_THRESHOLD and dynamic_edge_free(
            new_position,
            goal,
            active_robot,
            arrival_time,
        ):
            goal_node = RRTNode(
                goal[0],
                goal[1],
                parent=new_node,
                time=arrival_time + math.ceil(goal_distance / ROBOT_SPEED),
            )
            return extract_path(goal_node)

    return None


def replan_robot(robot: Robot) -> bool:
    """Plan a replacement path for one robot without stopping the rest."""
    if robot.goal is None:
        return False

    had_existing_route = bool(robot.path)
    robot.pending_yields.clear()
    robot.waiting_for_peer = False
    robot.status = "PLANNING"
    new_path = rrt(robot.position, robot.goal, robot)
    robot.cooldown = REPLAN_COOLDOWN if had_existing_route else 0

    if new_path:
        robot.path = new_path
        robot.path_index = 1
        robot.status = "READY"
        add_log(f"{robot.name}: alternative path found")
        broadcast_agent_state(robot)
        return True

    robot.path = []
    robot.path_index = 1
    robot.status = "WAITING"
    add_log(f"{robot.name}: no safe path found; waiting")
    broadcast_agent_state(robot)
    return False


def detect_conflict_with_peer(
    robot: Robot,
    peer_snapshot: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Find a future separation violation using only the peer's last message."""
    minimum_distance = 2 * ROBOT_RADIUS + SAFETY_DISTANCE
    snapshot_age = global_frame - int(peer_snapshot.get("received_frame", global_frame))

    for future_frame in range(0, PREDICTION_HORIZON + 1, 3):
        own_position = predict_position(robot, future_frame)
        peer_position = predict_peer_position(peer_snapshot, snapshot_age + future_frame)
        separation = distance_between(own_position, peer_position)
        if separation <= minimum_distance:
            return {
                "time": future_frame,
                "distance": separation,
                "own_position": own_position,
                "peer_position": peer_position,
            }
    return None


def agent_coordination_cycle(robot: Robot) -> None:
    """Let this robot independently detect conflicts and request right of way."""
    if (
        robot.goal is None
        or not robot.path
        or robot.pending_yields
        or robot.status not in {"READY", "NEGOTIATING"}
    ):
        return

    for peer_name, peer_snapshot in fresh_peer_states(robot):
        if peer_name in robot.pending_yields:
            continue

        conflict = detect_conflict_with_peer(robot, peer_snapshot)
        if conflict is None:
            continue

        own_key = (robot.wait_age, -robot.priority)
        peer_key = (
            int(peer_snapshot.get("wait_age", 0)),
            -int(peer_snapshot.get("priority", 0)),
        )
        if own_key >= peer_key or robot.cooldown > 0:
            continue

        conflict_id = (
            f"{min(robot.name, peer_name)}|{max(robot.name, peer_name)}|"
            f"{global_frame // NEGOTIATION_INTERVAL}"
        )
        sent = send_agent_message(
            robot,
            peer_name,
            "YIELD_REQUEST",
            {
                "conflict_id": conflict_id,
                "predicted_conflict_frame": conflict["time"],
                "separation": round(conflict["distance"], 2),
                "priority": robot.priority,
                "wait_age": robot.wait_age,
            },
        )
        if sent:
            robot.pending_yields[peer_name] = {
                "conflict_id": conflict_id,
                "sent_frame": global_frame,
                "attempts": 1,
            }
            robot.status = "NEGOTIATING"
            add_log(f"{robot.name} requested right of way from {peer_name}")
            broadcast_agent_state(robot)

def movement_segment_is_safe(robot: Robot, start: Point, end: Point) -> bool:
    """Validate a short motion step against moving hazards and peer snapshots."""
    segment_length = distance_between(start, end)
    samples = max(1, math.ceil(segment_length / COLLISION_SAMPLE_SPACING))
    minimum_separation = 2 * ROBOT_RADIUS + SAFETY_DISTANCE
    peers = fresh_peer_states(robot)

    for sample_index in range(1, samples + 1):
        fraction = sample_index / samples
        x = start[0] + (end[0] - start[0]) * fraction
        y = start[1] + (end[1] - start[1]) * fraction

        if not valid_at_time(x, y, fraction):
            return False

        for _peer_name, peer_snapshot in peers:
            snapshot_age = global_frame - int(peer_snapshot.get("received_frame", global_frame))
            peer_x, peer_y = predict_peer_position(peer_snapshot, snapshot_age + fraction)
            if math.hypot(x - peer_x, y - peer_y) <= minimum_separation:
                return False

    return True


def move_robot(robot: Robot) -> None:
    """Advance a robot along its current path while checking immediate safety."""
    if not robot.path or robot.pending_yields or robot.status in {"IDLE", "REACHED"}:
        return

    if robot.waiting_for_peer:
        if not peer_mesh_ready(robot):
            return
        robot.waiting_for_peer = False
        robot.status = "READY"
        add_log(f"{robot.name} resumed after peer heartbeats recovered")

    if robot.status in {"WAITING", "BLOCKED"}:
        return

    if not peer_mesh_ready(robot):
        robot.waiting_for_peer = True
        robot.status = "WAITING"
        add_log(f"{robot.name} holding position: peer heartbeat is missing or stale")
        broadcast_agent_state(robot)
        return

    if robot.path_index >= len(robot.path):
        robot.status = "REACHED"
        robot.wait_age = 0
        return

    remaining_movement = ROBOT_SPEED

    while remaining_movement > 0 and robot.path_index < len(robot.path):
        target = robot.path[robot.path_index]
        distance_to_target = distance_between(robot.position, target)

        if distance_to_target < 1e-6:
            robot.x, robot.y = target
            robot.path_index += 1
            continue

        movement = min(remaining_movement, distance_to_target)
        direction_x = (target[0] - robot.x) / distance_to_target
        direction_y = (target[1] - robot.y) / distance_to_target
        next_position = (
            robot.x + direction_x * movement,
            robot.y + direction_y * movement,
        )

        if not movement_segment_is_safe(robot, robot.position, next_position):
            add_log(f"{robot.name} paused: a moving hazard or peer occupies its path")
            if robot.goal is not None and robot.cooldown == 0:
                replan_robot(robot)
            else:
                robot.status = "WAITING"
            broadcast_agent_state(robot)
            return

        robot.x, robot.y = next_position
        remaining_movement -= movement

        if movement >= distance_to_target:
            robot.path_index += 1

    if robot.path_index >= len(robot.path):
        robot.status = "REACHED"
        robot.wait_age = 0
        add_log(f"{robot.name} reached its destination")
        broadcast_agent_state(robot)


def point_segment_distance(point: Point, start: Point, end: Point) -> float:
    """Return the shortest distance from a point to a line segment."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy

    if length_squared == 0:
        return distance_between(point, start)

    projection = (
        (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    ) / length_squared
    projection = clamp(projection, 0.0, 1.0)
    closest_point = (start[0] + projection * dx, start[1] + projection * dy)
    return distance_between(point, closest_point)


def path_affected_by_incident(robot: Robot, incident: Obstacle) -> bool:
    """Return True when a robot's remaining route intersects a new incident."""
    if not robot.path or robot.path_index >= len(robot.path):
        return False

    incident_x, incident_y, incident_radius = incident
    remaining_points = [robot.position, *robot.path[robot.path_index :]]
    clearance = incident_radius + ROBOT_RADIUS

    return any(
        point_segment_distance((incident_x, incident_y), start, end) <= clearance
        for start, end in zip(remaining_points, remaining_points[1:])
    )


def path_affected_by_moving_obstacle(robot: Robot, obstacle: MovingObstacle) -> bool:
    """Predict whether a moving hazard will cross a robot's remaining route."""
    if not robot.path or robot.path_index >= len(robot.path):
        return False

    points = [robot.position, *robot.path[robot.path_index :]]
    elapsed_frames = 0.0
    clearance = obstacle.radius + ROBOT_RADIUS + SAFETY_DISTANCE

    for start, end in zip(points, points[1:]):
        segment_length = distance_between(start, end)
        duration = max(1, math.ceil(segment_length / ROBOT_SPEED))
        samples = max(1, math.ceil(duration / 3))
        for sample_index in range(samples + 1):
            fraction = sample_index / samples
            robot_x = start[0] + (end[0] - start[0]) * fraction
            robot_y = start[1] + (end[1] - start[1]) * fraction
            hazard_x, hazard_y = predict_moving_obstacle(
                obstacle, elapsed_frames + duration * fraction
            )
            if math.hypot(robot_x - hazard_x, robot_y - hazard_y) <= clearance:
                return True
        elapsed_frames += duration

    return False


def introduce_moving_obstacle(x: int, y: int) -> None:
    """Add a patrol hazard and replan only routes predicted to intersect it."""
    global dynamic_obstacle_counter

    radius = 22.0
    for robot in robots:
        if distance_between((x, y), robot.position) <= radius + ROBOT_RADIUS + SAFETY_DISTANCE:
            set_status("Moving hazard not placed: choose a point farther from the robots.")
            return
    if not valid_static(x, y):
        set_status("Moving hazard not placed: choose a free point away from static obstacles.")
        return
    for existing in moving_obstacles:
        if distance_between((x, y), (existing.x, existing.y)) <= radius + existing.radius + SAFETY_DISTANCE:
            set_status("Moving hazard not placed: too close to another moving hazard.")
            return

    half_width, half_height = 145.0, 105.0
    min_x = max(ROBOT_RADIUS + radius, x - half_width)
    max_x = min(MAP_WIDTH - ROBOT_RADIUS - radius, x + half_width)
    min_y = max(HEADER_HEIGHT + ROBOT_RADIUS + radius, y - half_height)
    max_y = min(WINDOW_HEIGHT - ROBOT_RADIUS - radius, y + half_height)
    angle = random.uniform(0.0, math.tau)
    speed = 1.0

    obstacle = MovingObstacle(
        name=f"D{dynamic_obstacle_counter}",
        x=float(x),
        y=float(y),
        radius=radius,
        vx=math.cos(angle) * speed if max_x - min_x > 20 else 0.0,
        vy=math.sin(angle) * speed if max_y - min_y > 20 else 0.0,
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
    )
    dynamic_obstacle_counter += 1
    moving_obstacles.append(obstacle)

    affected = [
        robot for robot in robots
        if path_affected_by_moving_obstacle(robot, obstacle)
    ]
    for robot in affected:
        add_log(f"{obstacle.name} threatens {robot.name}; local replanning started")
        if robot.cooldown == 0:
            replan_robot(robot)

    set_status(
        f"Moving hazard {obstacle.name} added. {len(affected)} route(s) required recovery."
    )
    add_log(f"Added moving hazard {obstacle.name} at ({x}, {y})")


def introduce_incident(x: int, y: int) -> None:
    """Add a circular obstacle and replan only robots whose routes are affected."""
    for robot in robots:
        if distance_between((x, y), robot.position) <= INCIDENT_RADIUS + ROBOT_RADIUS:
            set_status("Incident not placed: the selected location is too close to a robot.")
            return

    incident = (float(x), float(y), float(INCIDENT_RADIUS))
    obstacles.append(incident)
    affected_robots = [
        robot for robot in robots if path_affected_by_incident(robot, incident)
    ]

    for robot in affected_robots:
        add_log(f"Incident affects {robot.name}; local replanning started")
        replan_robot(robot)

    if robots:
        origin = robots[0]
        for peer_name in agent_network.addresses:
            if peer_name != origin.name:
                send_agent_message(
                    origin, peer_name, "INCIDENT_ALERT",
                    {"x": x, "y": y, "radius": INCIDENT_RADIUS},
                )

    set_status(
        f"Incident added. {len(affected_robots)} robot(s) needed a new route."
    )
    add_log(f"New incident introduced at ({x}, {y})")

def execute_robots() -> None:
    """Advance hazards and let each agent coordinate from received messages."""
    global global_frame
    global_frame += 1

    update_moving_obstacles()
    process_network_messages()

    # Every robot runs its own conflict check against its local peer cache.
    for robot in robots:
        if robot.cooldown > 0:
            robot.cooldown -= 1
        retry_unacknowledged_yield_requests(robot)

        if global_frame % NEGOTIATION_INTERVAL == 0:
            agent_coordination_cycle(robot)

        if robot.status in {"READY", "NEGOTIATING"} or robot.waiting_for_peer:
            move_robot(robot)

        if global_frame - robot.last_state_broadcast >= COMMUNICATION_INTERVAL:
            broadcast_agent_state(robot)

    if global_frame % RETRY_INTERVAL == 0:
        for robot in robots:
            if (
                robot.status in {"WAITING", "BLOCKED"}
                and not robot.pending_yields
                and robot.goal is not None
                and robot.cooldown == 0
            ):
                replan_robot(robot)


def reset_simulation() -> None:
    """Restore the fleet, patrol hazards, static map, and message state."""
    global robots, obstacles, moving_obstacles, dynamic_obstacle_counter
    global selected_robot, simulation_running, incident_mode, dynamic_obstacle_mode
    global global_frame

    robots = create_robots()
    obstacles = INITIAL_OBSTACLES.copy()
    moving_obstacles = [MovingObstacle(**item) for item in INITIAL_MOVING_OBSTACLES]
    dynamic_obstacle_counter = len(moving_obstacles) + 1
    selected_robot = None
    simulation_running = False
    incident_mode = False
    dynamic_obstacle_mode = False
    global_frame = 0
    event_log.clear()

    agent_network.poll()
    publish_initial_agent_states()
    set_status("Simulation reset. Select a robot and assign a destination.")

def draw_map() -> None:
    """Draw the map background and subtle reference grid."""
    screen.fill(COLORS["map"], (0, HEADER_HEIGHT, MAP_WIDTH, WINDOW_HEIGHT - HEADER_HEIGHT))

    for x in range(0, MAP_WIDTH + 1, GRID_SPACING):
        color = COLORS["grid_major"] if x % (GRID_SPACING * 4) == 0 else COLORS["grid"]
        pygame.draw.line(screen, color, (x, HEADER_HEIGHT), (x, WINDOW_HEIGHT), 1)

    for y in range(HEADER_HEIGHT, WINDOW_HEIGHT + 1, GRID_SPACING):
        color = COLORS["grid_major"] if y % (GRID_SPACING * 4) == 0 else COLORS["grid"]
        pygame.draw.line(screen, color, (0, y), (MAP_WIDTH, y), 1)

    pygame.draw.rect(
        screen,
        COLORS["grid_major"],
        (0, HEADER_HEIGHT, MAP_WIDTH, WINDOW_HEIGHT - HEADER_HEIGHT),
        width=1,
    )


def draw_obstacles() -> None:
    """Draw obstacle bodies and their robot-clearance boundaries."""
    for obstacle_x, obstacle_y, radius in obstacles:
        center = (int(obstacle_x), int(obstacle_y))
        pygame.draw.circle(
            screen,
            (42, 52, 68),
            (center[0] + 4, center[1] + 5),
            int(radius),
        )
        pygame.draw.circle(
            screen,
            (46, 58, 76),
            center,
            int(radius + ROBOT_RADIUS),
            width=1,
        )
        pygame.draw.circle(screen, COLORS["obstacle"], center, int(radius))
        pygame.draw.circle(
            screen,
            COLORS["obstacle_edge"],
            center,
            int(radius),
            width=2,
        )
        pygame.draw.circle(screen, (83, 97, 117), center, 4)


def draw_moving_obstacles() -> None:
    """Render moving hazards with a patrol boundary and velocity direction."""
    for obstacle in moving_obstacles:
        center = (round(obstacle.x), round(obstacle.y))
        if obstacle.max_x > obstacle.min_x:
            pygame.draw.line(
                screen,
                COLORS["moving_obstacle_dark"],
                (round(obstacle.min_x), round(obstacle.y)),
                (round(obstacle.max_x), round(obstacle.y)),
                1,
            )
        if obstacle.max_y > obstacle.min_y:
            pygame.draw.line(
                screen,
                COLORS["moving_obstacle_dark"],
                (round(obstacle.x), round(obstacle.min_y)),
                (round(obstacle.x), round(obstacle.max_y)),
                1,
            )
        clearance_radius = int(obstacle.radius + ROBOT_RADIUS + SAFETY_DISTANCE)
        pygame.draw.circle(
            screen,
            COLORS["moving_obstacle_dark"],
            center,
            clearance_radius,
            width=1,
        )
        pygame.draw.circle(
            screen,
            COLORS["moving_obstacle"],
            center,
            int(obstacle.radius),
        )
        pygame.draw.circle(
            screen,
            (255, 224, 166),
            center,
            int(obstacle.radius),
            width=2,
        )

        speed = math.hypot(obstacle.vx, obstacle.vy)
        if speed > 1e-6:
            direction = (obstacle.vx / speed, obstacle.vy / speed)
            arrow_end = (
                round(obstacle.x + direction[0] * (obstacle.radius + 12)),
                round(obstacle.y + direction[1] * (obstacle.radius + 12)),
            )
            pygame.draw.line(screen, COLORS["text"], center, arrow_end, 2)
            pygame.draw.circle(screen, COLORS["text"], arrow_end, 3)

        label = font_tiny.render(obstacle.name, True, (31, 27, 19))
        screen.blit(label, label.get_rect(center=center))


def draw_goal(robot: Robot) -> None:
    """Draw a clear target marker for a robot's assigned destination."""
    if robot.goal is None:
        return

    goal_x, goal_y = map(int, robot.goal)
    pygame.draw.circle(screen, robot.color, (goal_x, goal_y), 14, width=2)
    pygame.draw.circle(screen, COLORS["success"], (goal_x, goal_y), 4)
    pygame.draw.line(screen, robot.color, (goal_x - 20, goal_y), (goal_x - 11, goal_y), 2)
    pygame.draw.line(screen, robot.color, (goal_x + 11, goal_y), (goal_x + 20, goal_y), 2)
    pygame.draw.line(screen, robot.color, (goal_x, goal_y - 20), (goal_x, goal_y - 11), 2)
    pygame.draw.line(screen, robot.color, (goal_x, goal_y + 11), (goal_x, goal_y + 20), 2)


def draw_paths() -> None:
    """Draw each robot's remaining route and a few predicted future positions."""
    for robot in robots:
        if not robot.path or robot.status in {"IDLE", "REACHED"}:
            continue

        remaining_path = [robot.position, *robot.path[robot.path_index :]]
        if len(remaining_path) >= 2:
            points = [(round(x), round(y)) for x, y in remaining_path]
            pygame.draw.lines(screen, (10, 15, 24), False, points, 7)
            pygame.draw.lines(screen, robot.color, False, points, 3)

            for point in points[1:-1:2]:
                pygame.draw.circle(screen, robot.color, point, 3)
        for future_frame in (30, 60, 90):
            predicted_x, predicted_y = predict_position(robot, future_frame)
            pygame.draw.circle(
                screen,
                robot.color,
                (round(predicted_x), round(predicted_y)),
                5,
                width=1,
            )


def status_color(status: str) -> tuple[int, int, int]:
    return {
        "READY": COLORS["success"],
        "REACHED": COLORS["success"],
        "PLANNING": COLORS["accent"],
        "NEGOTIATING": COLORS["warning"],
        "WAITING": COLORS["warning"],
        "BLOCKED": COLORS["danger"],
    }.get(status, COLORS["muted"])


def draw_robot(robot: Robot) -> None:
    """Render one robot, including selection, heading, label, and status."""
    x, y = round(robot.x), round(robot.y)

    if robot is selected_robot:
        pygame.draw.circle(screen, (255, 207, 96), (x, y), ROBOT_RADIUS + 10, width=2)

    pygame.draw.circle(screen, (8, 13, 22), (x + 2, y + 4), ROBOT_RADIUS + 2)
    pygame.draw.circle(screen, robot.color, (x, y), ROBOT_RADIUS)
    pygame.draw.circle(screen, (225, 239, 255), (x, y), ROBOT_RADIUS, width=2)
    pygame.draw.circle(screen, (20, 31, 47), (x, y), 5)

    # A short heading line points toward the next waypoint.
    if robot.path and robot.path_index < len(robot.path):
        target_x, target_y = robot.path[robot.path_index]
        heading_length = max(1.0, distance_between(robot.position, (target_x, target_y)))
        heading_end = (
            round(x + (target_x - x) / heading_length * (ROBOT_RADIUS + 8)),
            round(y + (target_y - y) / heading_length * (ROBOT_RADIUS + 8)),
        )
        pygame.draw.line(screen, COLORS["text"], (x, y), heading_end, 2)

    name_surface = font_small.render(robot.name, True, COLORS["text"])
    name_background = pygame.Rect(0, 0, name_surface.get_width() + 12, 20)
    name_background.center = (x, y - 37)
    pygame.draw.rect(screen, (23, 34, 50), name_background, border_radius=6)
    screen.blit(name_surface, (name_background.x + 6, name_background.y + 3))

    current_status = font_tiny.render(robot.status, True, status_color(robot.status))
    screen.blit(current_status, (x - current_status.get_width() // 2, y + 27))


def draw_map_legend() -> None:
    """Show the route, goal, static obstacle, and moving hazard symbols."""
    legend_rect = pygame.Rect(16, WINDOW_HEIGHT - 48, 390, 32)
    pygame.draw.rect(screen, (20, 29, 43), legend_rect, border_radius=8)
    pygame.draw.rect(screen, COLORS["card_border"], legend_rect, width=1, border_radius=8)

    pygame.draw.line(screen, COLORS["accent"], (29, legend_rect.centery), (49, legend_rect.centery), 3)
    draw_text(screen, "Route", (55, legend_rect.y + 9), COLORS["muted"], font_small)
    pygame.draw.circle(screen, COLORS["success"], (115, legend_rect.centery), 5)
    draw_text(screen, "Goal", (127, legend_rect.y + 9), COLORS["muted"], font_small)
    pygame.draw.circle(screen, COLORS["obstacle_edge"], (184, legend_rect.centery), 7, 2)
    draw_text(screen, "Static", (196, legend_rect.y + 9), COLORS["muted"], font_small)
    pygame.draw.circle(screen, COLORS["moving_obstacle"], (267, legend_rect.centery), 7)
    draw_text(screen, "Moving hazard", (280, legend_rect.y + 9), COLORS["muted"], font_small)


def draw_button(
    rect: pygame.Rect,
    label: str,
    color: tuple[int, int, int],
    mouse_position: tuple[int, int],
) -> None:
    """Draw a toolbar button with a subtle hover state."""
    button_color = tuple(min(255, channel + 18) for channel in color) if rect.collidepoint(mouse_position) else color
    pygame.draw.rect(screen, button_color, rect, border_radius=8)
    pygame.draw.rect(screen, (255, 255, 255, 30), rect, width=1, border_radius=8)
    label_surface = font_button.render(label, True, (248, 251, 255))
    screen.blit(label_surface, label_surface.get_rect(center=rect.center))


def draw_header() -> None:
    """Draw the title bar and the four main simulation controls."""
    pygame.draw.rect(screen, COLORS["header"], (0, 0, WINDOW_WIDTH, HEADER_HEIGHT))
    pygame.draw.line(screen, COLORS["card_border"], (0, HEADER_HEIGHT - 1), (WINDOW_WIDTH, HEADER_HEIGHT - 1), 1)

    draw_text(screen, "MULTI-ROBOT COORDINATION", (22, 15), COLORS["text"], font_title)
    draw_text(
        screen,
        "RRT PLANNING  /  UDP AGENT MESSAGING  /  MOVING-HAZARD AVOIDANCE",
        (23, 48),
        COLORS["muted"],
        font_tiny,
    )

    mouse_position = pygame.mouse.get_pos()
    draw_button(plan_button, "PLAN ALL", (42, 105, 178), mouse_position)
    draw_button(
        start_button,
        "PAUSE" if simulation_running else "START",
        (38, 132, 91),
        mouse_position,
    )
    draw_button(incident_button, "ADD INCIDENT", (155, 100, 42), mouse_position)
    draw_button(reset_button, "RESET", (139, 65, 77), mouse_position)


def draw_robot_card(robot: Robot, y: int) -> None:
    """Draw one fleet-status card in the right-hand dashboard."""
    card = pygame.Rect(MAP_WIDTH + 18, y, SIDEBAR_WIDTH - 36, 70)
    pygame.draw.rect(screen, COLORS["card"], card, border_radius=10)
    pygame.draw.rect(screen, COLORS["card_border"], card, width=1, border_radius=10)
    pygame.draw.rect(screen, robot.color, (card.x, card.y + 10, 4, 50), border_radius=2)

    draw_text(screen, robot.name, (card.x + 14, card.y + 10), COLORS["text"], font_body)

    status_label = robot.status
    status_surface = font_tiny.render(status_label, True, status_color(robot.status))
    status_background = pygame.Rect(card.right - status_surface.get_width() - 24, card.y + 12, status_surface.get_width() + 14, 19)
    pygame.draw.rect(screen, (38, 52, 69), status_background, border_radius=6)
    screen.blit(status_surface, (status_background.x + 7, status_background.y + 4))

    if robot.goal is None:
        detail = "No destination assigned"
    else:
        detail = f"Goal {int(robot.goal[0])}, {int(robot.goal[1])}"
    detail += f"   |   Peers heard: {len(fresh_peer_states(robot))}"
    draw_text(screen, detail, (card.x + 14, card.y + 39), COLORS["muted"], font_small)


def draw_dashboard() -> None:
    """Draw fleet status, summary metrics, instructions, and recent events."""
    panel = pygame.Rect(MAP_WIDTH, HEADER_HEIGHT, SIDEBAR_WIDTH, WINDOW_HEIGHT - HEADER_HEIGHT)
    pygame.draw.rect(screen, COLORS["panel"], panel)
    pygame.draw.line(screen, COLORS["card_border"], (MAP_WIDTH, HEADER_HEIGHT), (MAP_WIDTH, WINDOW_HEIGHT), 1)

    draw_text(screen, "FLEET STATUS", (MAP_WIDTH + 18, 104), COLORS["text"], font_body)
    draw_text(screen, f"{len(robots)} agents  |  direct UDP peer mesh", (MAP_WIDTH + 18, 128), COLORS["muted"], font_tiny)

    for index, robot in enumerate(robots):
        draw_robot_card(robot, 151 + index * 79)

    active_count = sum(robot.status in {"READY", "NEGOTIATING", "PLANNING"} for robot in robots)
    waiting_count = sum(robot.status in {"WAITING", "BLOCKED"} for robot in robots)
    reached_count = sum(robot.status == "REACHED" for robot in robots)

    metrics_rect = pygame.Rect(MAP_WIDTH + 18, 478, SIDEBAR_WIDTH - 36, 76)
    pygame.draw.rect(screen, COLORS["card"], metrics_rect, border_radius=10)
    pygame.draw.rect(screen, COLORS["card_border"], metrics_rect, width=1, border_radius=10)

    metric_items = [
        ("ACTIVE", active_count, COLORS["success"]),
        ("WAITING", waiting_count, COLORS["warning"]),
        ("REACHED", reached_count, COLORS["accent"]),
    ]
    for index, (label, value, color) in enumerate(metric_items):
        center_x = metrics_rect.x + 48 + index * 87
        value_surface = font_title.render(str(value), True, color)
        screen.blit(value_surface, value_surface.get_rect(center=(center_x, metrics_rect.y + 28)))
        label_surface = font_tiny.render(label, True, COLORS["muted"])
        screen.blit(label_surface, label_surface.get_rect(center=(center_x, metrics_rect.y + 57)))

    network_line = (
        f"UDP messages  TX {agent_network.messages_sent}  /  "
        f"RX {agent_network.messages_received}"
    )
    draw_text(screen, network_line, (MAP_WIDTH + 18, 563), COLORS["network"], font_tiny)
    draw_text(screen, "RECENT ACTIVITY", (MAP_WIDTH + 18, 584), COLORS["text"], font_small)
    if event_log:
        for index, message in enumerate(event_log[-4:]):
            short_message = message if len(message) <= 43 else message[:40] + "..."
            draw_text(
                screen,
                f"• {short_message}",
                (MAP_WIDTH + 19, 605 + index * 17),
                COLORS["muted"],
                font_tiny,
            )
    else:
        draw_text(screen, "No events yet", (MAP_WIDTH + 19, 605), COLORS["muted"], font_tiny)

    instructions_y = 690
    draw_text(screen, "QUICK CONTROLS", (MAP_WIDTH + 18, instructions_y), COLORS["text"], font_small)
    draw_text(screen, "Click robot  →  choose destination", (MAP_WIDTH + 18, instructions_y + 23), COLORS["muted"], font_tiny)
    draw_text(screen, "P  Plan all     SPACE  Start / pause", (MAP_WIDTH + 18, instructions_y + 41), COLORS["muted"], font_tiny)
    draw_text(screen, "I  Static incident     D  Moving hazard", (MAP_WIDTH + 18, instructions_y + 59), COLORS["muted"], font_tiny)
    draw_text(screen, "R  Reset     ESC  Cancel placement", (MAP_WIDTH + 18, instructions_y + 75), COLORS["muted"], font_tiny)


def draw_status_bar() -> None:
    """Show the current instruction along the bottom edge of the map."""
    message = status_message
    if len(message) > 100:
        message = message[:97] + "..."
    draw_text(screen, message, (17, WINDOW_HEIGHT - 70), COLORS["text"], font_small)


def render() -> None:
    """Render one complete frame."""
    screen.fill(COLORS["background"])
    draw_map()
    draw_obstacles()
    draw_moving_obstacles()

    for robot in robots:
        draw_goal(robot)

    draw_paths()
    for robot in robots:
        draw_robot(robot)

    draw_map_legend()
    draw_header()
    draw_dashboard()
    draw_status_bar()
    pygame.display.flip()

def plan_all_robots() -> None:
    """Generate or refresh routes for every robot with an assigned goal."""
    planned = 0
    for robot in robots:
        if robot.goal is not None:
            planned += int(replan_robot(robot))
    set_status(f"Planning finished: {planned} robot(s) received a safe route.")


def toggle_simulation() -> None:
    """Start or pause the simulation when at least one robot has a goal."""
    global simulation_running

    can_run = any(
        robot.goal is not None and robot.status in {"READY", "NEGOTIATING", "WAITING"}
        for robot in robots
    )
    if not can_run:
        set_status("Assign a destination and plan a route before starting.")
        return

    simulation_running = not simulation_running
    set_status("Simulation running." if simulation_running else "Simulation paused.")


def handle_map_click(position: tuple[int, int]) -> None:
    """Select a robot or assign a destination, depending on the current selection."""
    global selected_robot, incident_mode, dynamic_obstacle_mode
    mouse_x, mouse_y = position

    if dynamic_obstacle_mode:
        introduce_moving_obstacle(mouse_x, mouse_y)
        dynamic_obstacle_mode = False
        return

    if incident_mode:
        introduce_incident(mouse_x, mouse_y)
        incident_mode = False
        return

    clicked_robot = next(
        (
            robot
            for robot in robots
            if distance_between((mouse_x, mouse_y), robot.position) <= ROBOT_RADIUS + 8
        ),
        None,
    )

    if clicked_robot is not None:
        selected_robot = clicked_robot
        set_status(f"{selected_robot.name} selected. Click an empty map location to set its goal.")
        return

    if selected_robot is None:
        set_status("Select a robot before assigning a destination.")
        return

    if not valid_at_time(mouse_x, mouse_y, 0):
        set_status("Invalid destination: choose a free location away from static and moving hazards.")
        return

    selected_robot.goal = (float(mouse_x), float(mouse_y))
    selected_robot.path = []
    selected_robot.path_index = 1
    selected_robot.status = "WAITING"
    selected_robot.waiting_for_peer = False
    selected_robot.wait_age = 0
    set_status(f"Destination assigned to {selected_robot.name}. Planning route...")
    replan_robot(selected_robot)


def handle_event(event: pygame.event.Event) -> bool:
    """Handle one Pygame event. Return False when the user closes the window."""
    global incident_mode, dynamic_obstacle_mode

    if event.type == pygame.QUIT:
        return False

    if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_ESCAPE and (incident_mode or dynamic_obstacle_mode):
            incident_mode = False
            dynamic_obstacle_mode = False
            set_status("Placement mode cancelled.")
        elif event.key == pygame.K_p:
            plan_all_robots()
        elif event.key == pygame.K_SPACE:
            toggle_simulation()
        elif event.key == pygame.K_i:
            incident_mode = True
            dynamic_obstacle_mode = False
            set_status("Static incident mode: click a free map location.")
        elif event.key == pygame.K_d:
            dynamic_obstacle_mode = True
            incident_mode = False
            set_status("Moving hazard mode: click its starting position on the map.")
        elif event.key == pygame.K_r:
            reset_simulation()

    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        mouse_x, mouse_y = event.pos

        if plan_button.collidepoint(event.pos):
            plan_all_robots()
        elif start_button.collidepoint(event.pos):
            toggle_simulation()
        elif incident_button.collidepoint(event.pos):
            incident_mode = True
            dynamic_obstacle_mode = False
            set_status("Static incident mode: click a free location. Press ESC to cancel.")
        elif reset_button.collidepoint(event.pos):
            reset_simulation()
        elif mouse_x < MAP_WIDTH and mouse_y >= HEADER_HEIGHT:
            handle_map_click(event.pos)

    return True


def main() -> None:
    """Run the Pygame client and its per-robot UDP agent endpoints."""
    running = True
    publish_initial_agent_states()

    try:
        while running:
            clock.tick(FPS)

            for event in pygame.event.get():
                running = handle_event(event)
                if not running:
                    break

            if simulation_running:
                execute_robots()
            else:
                process_network_messages()
                for robot in robots:
                    if global_frame - robot.last_state_broadcast >= COMMUNICATION_INTERVAL:
                        broadcast_agent_state(robot)

            render()
    finally:
        agent_network.close()
        pygame.quit()


if __name__ == "__main__":
    main()
