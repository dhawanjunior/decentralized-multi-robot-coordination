# Decentralized Multi-Robot Coordination

## 1. Project Overview

This project explores decentralized coordination among multiple autonomous robots operating in a shared, dynamic environment.

The primary objective is to enable robots to navigate independently while coordinating with other agents to avoid collisions, resolve trajectory conflicts, and recover from unexpected environmental disturbances.

Unlike conventional centralized approaches, where a single controller manages the entire fleet, this framework gives each robot its own navigation state, planned trajectory, peer information, and coordination logic.

The system currently simulates four autonomous robots using Pygame, with direct UDP communication between agents.

## 2. How the System Works

The framework consists of five main stages:

### A. Independent Path Planning

Each robot receives a destination and independently generates a collision-free trajectory using the **Rapidly-exploring Random Tree (RRT)** algorithm.

The planner:
- Samples random positions across the continuous 2D environment.
- Occasionally samples the goal directly to accelerate exploration.
- Extends the tree toward the nearest existing node.
- Validates candidate paths against static obstacles, moving hazards, and predicted robot positions.
- Estimates arrival time for each node to account for dynamic obstacles and other agents.

This makes the planner time-aware rather than relying exclusively on static geometric collision checking.

### B. Peer-to-Peer Communication

Robots exchange information using independent UDP sockets and JSON-based messages.

Each agent periodically broadcasts:
- Current position.
- Remaining planned trajectory.
- Navigation status.
- Destination.
- Movement speed.
- Coordination priority.

Every robot maintains its own local cache of peer information and uses these snapshots to estimate where other robots will be in the future.

Communication is non-blocking, allowing the simulation and agent logic to continue without waiting for message reception.

### C. Predictive Collision Detection and Negotiation

Before executing their trajectories, robots evaluate potential conflicts with other agents.

The system predicts future robot positions using their current trajectories and identifies situations where the predicted separation falls below the required safety distance.

When a conflict is detected:
1. The robot identifies the conflicting agent.
2. Agents compare their priorities and waiting times.
3. A `YIELD_REQUEST` message is transmitted.
4. The receiving agent responds through `YIELD_ACK`.
5. The coordination logic triggers route reconsideration and replanning.
6. Unresolved requests are retried, with the robot eventually holding position when communication fails.

The objective is to resolve conflicts through local coordination instead of requiring centralized intervention.

### D. Dynamic Obstacle Avoidance

The environment includes both static obstacles and moving hazards.

Moving obstacles follow bounded trajectories and reverse direction at their patrol boundaries.

The planner estimates their future positions and checks whether a robot's planned trajectory will intersect them.

Additionally, robots continuously validate their immediate movement before advancing. When a trajectory becomes unsafe, the robot pauses or generates an alternative route.

### E. Incident Detection and Recovery

One of the main focuses of this project is **localized recovery under unexpected environmental disturbances**.

When a new static obstacle or moving hazard is introduced:

1. The system evaluates which existing trajectories are affected.
2. Only robots with potentially unsafe routes are selected for recovery.
3. Affected robots independently generate alternative trajectories.
4. Their updated plans are shared with other agents.
5. Unaffected robots continue executing their existing trajectories.

This approach aims to minimize unnecessary fleet-wide interruptions during environmental changes.

## 3. Current Implementation

The current implementation includes:

- Four simulated autonomous robot agents.
- Continuous-space, time-aware RRT path planning.
- Static and moving obstacle environments.
- Independent agent state and trajectory management.
- Peer-to-peer UDP communication.
- Future-position prediction and collision checking.
- Priority-based conflict negotiation.
- Local path replanning and incident recovery.
- Pygame visualization with robot status, trajectories, communication statistics, and event monitoring.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Simulation | Pygame |
| Path Planning | RRT |
| Communication | UDP Sockets |
| Message Protocol | JSON |
| Coordination | Multi-Agent Systems |
| Collision Avoidance | Predictive Trajectory Validation |

## 5. Future Research Directions

The next stage is to move beyond simulation-level coordination toward a more robust and scalable decentralized robotic system.

**Uncertainty-Aware Coordination:** Integrate Bayesian methods to represent uncertainty in robot localization, motion prediction, and trajectory estimation.

**Advanced Distributed Negotiation:** Improve conflict resolution, deadlock handling, fairness, and coordination when multiple robots compete for shared navigation space.

**Communication Robustness:** Investigate communication delays, packet loss, asynchronous updates, and recovery during temporary network failures.

**Scalable Multi-Agent Planning:** Evaluate the framework with larger robot fleets and more complex environments while minimizing communication and planning overhead.

**Real-World Deployment:** Integrate the architecture with ROS 2 and physical mobile robots to evaluate decentralized coordination under real sensor and motion constraints.

## 6. Research Objective

The broader objective is to investigate how autonomous robots can maintain safe, coordinated operation in dynamic environments through local decision-making, predictive reasoning, and decentralized communication.

Rather than stopping an entire fleet when a conflict or disturbance occurs, the system aims to support selective intervention, collaborative navigation, and autonomous recovery.
