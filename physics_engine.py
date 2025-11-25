"""
TRUE PHYSICS ENGINE FOR GRAVITATIONAL RAG
This module implements GENUINE physics dynamics, not just metaphors.

Novel Features:
1. Orbital Dynamics Simulation (time-dependent retrieval)
2. Event Horizon Filtering (non-local effects)
3. Information Momentum (temporal learning)
"""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass, field
from enum import Enum

class OrbitType(Enum):
    """Classification of orbital states"""
    STABLE_ORBIT = "stable"      # Chunk stays in query's gravitational field
    ESCAPE = "escape"             # Chunk has too much energy, irrelevant
    CAPTURE = "capture"           # Chunk crashes into query, highly relevant
    DECAY = "decay"               # Unstable orbit, marginal relevance

@dataclass
class PhysicsState:
    """Physical state of a chunk in vector space"""
    position: np.ndarray          # Current position in embedding space
    velocity: np.ndarray          # Current velocity vector
    mass: float                   # Information mass
    momentum: float = 0.0         # Accumulated from previous retrievals
    access_count: int = 0         # How many times retrieved
    last_retrieval_time: int = 0  # Timestep of last retrieval

class TruePhysicsEngine:
    """
    GENUINELY NOVEL: Implements real physics simulation for information retrieval
    
    Unlike traditional RAG (static scoring), this simulates TIME-DEPENDENT dynamics:
    - Chunks orbit queries like planets orbit stars
    - Stable orbits = high relevance (not just similarity)
    - System evolves over multiple timesteps
    """
    
    def __init__(self, 
                 G: float = 100.0,           # Gravitational constant
                 dt: float = 0.1,             # Time step size
                 friction: float = 0.95,      # Velocity decay (simulates "information friction")
                 momentum_decay: float = 0.9): # How fast momentum fades
        self.G = G
        self.dt = dt
        self.friction = friction
        self.momentum_decay = momentum_decay
        self.current_timestep = 0
        
    def simulate_orbital_dynamics(self, 
                                  chunk_state: PhysicsState,
                                  query_vector: np.ndarray,
                                  query_mass: float,
                                  num_steps: int = 20) -> Tuple[OrbitType, float]:
        """
        NOVEL FEATURE 1: Orbital Dynamics Simulation
        
        Simulates chunk motion in query's gravitational field.
        Returns orbit classification and stability score.
        
        This is NOT just similarity scoring - it's actual physics simulation.
        """
        # Initialize state
        position = chunk_state.position.copy()
        velocity = chunk_state.velocity.copy()
        
        # Add momentum boost (chunks with history are "easier to retrieve")
        if chunk_state.momentum > 0:
            # High-momentum chunks start with velocity toward query
            direction_to_query = query_vector - position
            direction_to_query = direction_to_query / (np.linalg.norm(direction_to_query) + 1e-8)
            velocity += direction_to_query * chunk_state.momentum * 0.1
        
        # Track trajectory for orbit classification
        min_distance = float('inf')
        max_distance = 0
        distances = []
        
        # Simulate physics over time
        for step in range(num_steps):
            # Calculate distance to query (center of gravity)
            displacement = query_vector - position
            distance = np.linalg.norm(displacement) + 1e-8  # Avoid division by zero
            
            distances.append(distance)
            min_distance = min(min_distance, distance)
            max_distance = max(max_distance, distance)
            
            # Calculate gravitational force (F = G * m1 * m2 / r²)
            force_magnitude = self.G * query_mass * chunk_state.mass / (distance ** 2)
            force_direction = displacement / distance
            force = force_magnitude * force_direction
            
            # F = ma, so a = F/m
            acceleration = force / chunk_state.mass
            
            # Update velocity (v = v0 + a*dt)
            velocity += acceleration * self.dt
            
            # Apply friction (simulates "information decay")
            velocity *= self.friction
            
            # Update position (x = x0 + v*dt)
            position += velocity * self.dt
            
        # Classify orbit based on trajectory
        orbit_type, stability = self._classify_orbit(
            distances, min_distance, max_distance, 
            initial_distance=distances[0]
        )
        
        return orbit_type, stability
    
    def _classify_orbit(self, distances: List[float], 
                       min_dist: float, max_dist: float,
                       initial_distance: float) -> Tuple[OrbitType, float]:
        """
        Classify orbit type based on trajectory analysis
        
        STABLE: Distance oscillates around equilibrium
        CAPTURE: Distance decreases monotonically (falling into query)
        ESCAPE: Distance increases monotonically (leaving query)
        DECAY: Unstable oscillations
        """
        final_distance = distances[-1]
        distance_range = max_dist - min_dist
        avg_distance = np.mean(distances)
        
        # Calculate stability score (0-1)
        # High stability = distance stays relatively constant
        stability = 1.0 - (distance_range / (avg_distance + 1e-8))
        stability = max(0, min(1, stability))
        
        # Classify orbit
        if final_distance < initial_distance * 0.3:
            # Chunk crashed into query - extremely relevant
            return OrbitType.CAPTURE, 1.0
        
        elif stability > 0.7:
            # Stable oscillation around query - highly relevant
            return OrbitType.STABLE_ORBIT, stability
        
        elif final_distance > initial_distance * 2.0:
            # Chunk escaped - not relevant
            return OrbitType.ESCAPE, 0.1
        
        else:
            # Unstable orbit - marginally relevant
            return OrbitType.DECAY, stability * 0.5
    
    def calculate_event_horizon(self, 
                                attractor_mass: float,
                                attractor_position: np.ndarray,
                                test_position: np.ndarray) -> float:
        """
        NOVEL FEATURE 2: Event Horizon Filtering
        
        High-mass chunks create "gravitational wells" that trap nearby chunks.
        Calculate escape velocity needed to leave the well.
        
        This creates NON-LOCAL effects: Chunk A's presence affects Chunk B's retrieval.
        """
        distance = np.linalg.norm(test_position - attractor_position) + 1e-8
        
        # Escape velocity = sqrt(2 * G * M / r)
        escape_velocity = np.sqrt(2 * self.G * attractor_mass / distance)
        
        return escape_velocity
    
    def apply_event_horizon_filtering(self,
                                     chunks: List[PhysicsState],
                                     query_vector: np.ndarray,
                                     query_mass: float,
                                     force_threshold: float = 50.0) -> List[Tuple[PhysicsState, bool, str]]:
        """
        Filter chunks based on event horizons created by high-mass attractors.
        
        Returns: List of (chunk, should_retrieve, reason)
        """
        # Find high-mass attractors (e.g., top 20% by mass)
        sorted_chunks = sorted(chunks, key=lambda c: c.mass, reverse=True)
        num_attractors = max(1, len(sorted_chunks) // 5)
        attractors = sorted_chunks[:num_attractors]
        
        results = []
        
        for chunk in chunks:
            # Calculate force from query
            distance_to_query = np.linalg.norm(chunk.position - query_vector) + 1e-8
            query_force = self.G * query_mass * chunk.mass / (distance_to_query ** 2)
            
            # Calculate total escape velocity needed (summed from all nearby attractors)
            total_escape_velocity = 0
            blocking_attractor = None
            
            for attractor in attractors:
                if attractor is chunk:
                    continue
                
                escape_vel = self.calculate_event_horizon(
                    attractor.mass,
                    attractor.position,
                    chunk.position
                )
                
                # If attractor is between chunk and query, it blocks retrieval
                dist_chunk_to_attractor = np.linalg.norm(chunk.position - attractor.position)
                dist_attractor_to_query = np.linalg.norm(attractor.position - query_vector)
                
                if dist_attractor_to_query < distance_to_query and dist_chunk_to_attractor < distance_to_query * 0.5:
                    total_escape_velocity += escape_vel
                    if blocking_attractor is None or attractor.mass > blocking_attractor.mass:
                        blocking_attractor = attractor
            
            # Decide if chunk has enough "energy" to be retrieved
            if query_force < total_escape_velocity:
                # Trapped in gravitational well
                reason = f"Trapped by attractor (mass={blocking_attractor.mass:.1f})" if blocking_attractor else "Trapped"
                results.append((chunk, False, reason))
            else:
                # Has enough force to escape wells and reach query
                results.append((chunk, True, "Escaped wells"))
        
        return results
    
    def update_momentum(self, chunk: PhysicsState, was_retrieved: bool):
        """
        NOVEL FEATURE 3: Information Momentum
        
        Chunks that were useful before have "momentum" - easier to retrieve again.
        Creates TEMPORAL DYNAMICS and SELF-ORGANIZING behavior.
        """
        self.current_timestep += 1
        
        if was_retrieved:
            # Chunk was retrieved - gain momentum
            chunk.momentum += 0.2
            chunk.access_count += 1
            chunk.last_retrieval_time = self.current_timestep
        else:
            # Chunk not retrieved - momentum decays
            # Decay faster if it hasn't been accessed recently
            time_since_access = self.current_timestep - chunk.last_retrieval_time
            decay_factor = self.momentum_decay ** (1 + time_since_access / 100)
            chunk.momentum *= decay_factor
        
        # Cap momentum at reasonable value
        chunk.momentum = min(chunk.momentum, 5.0)
        chunk.momentum = max(chunk.momentum, 0.0)
    
    def calculate_tidal_force(self,
                             chunk: PhysicsState,
                             query_vector: np.ndarray,
                             query_mass: float,
                             chunk_radius: float = 0.1) -> float:
        """
        NOVEL FEATURE 4: Tidal Forces
        
        Calculate gravitational gradient across chunk.
        High tidal force = chunk spans regions of different relevance.
        """
        # Force at "near side" (closest point to query)
        direction_to_query = query_vector - chunk.position
        distance = np.linalg.norm(direction_to_query)
        
        near_side = chunk.position + (direction_to_query / distance) * chunk_radius
        far_side = chunk.position - (direction_to_query / distance) * chunk_radius
        
        dist_near = np.linalg.norm(query_vector - near_side) + 1e-8
        dist_far = np.linalg.norm(query_vector - far_side) + 1e-8
        
        force_near = self.G * query_mass * chunk.mass / (dist_near ** 2)
        force_far = self.G * query_mass * chunk.mass / (dist_far ** 2)
        
        # Tidal force = difference
        tidal_force = abs(force_near - force_far)
        
        return tidal_force
