# Python Particle Simulation

A modular 2D physics and particle simulation built in Python as part of an Electrical Engineering course at Chalmers University of Technology. The project models particle motion, forces, and constant gravitational fields using a clean separation between physics logic, visualization, and testing.

## Features
- **Physics Engine (`model.py`):** Simulates particle kinematics, dynamics, and interactions under applied forces and constant gravitational fields.
- **Experiments (`experiment_forces.py`, `experiment_inertial.py`):** Configurable scripts demonstrating inertial motion and force-based particle behavior.
- **Visualization (`view.py`):** Renders the particle simulation visually in real time.
- **Automated Testing (`test.py`):** Unit tests to verify the accuracy of the physical model and calculations.

## Project Structure
```text
.
├── model.py                # Core physics engine and particle classes
├── view.py                 # Visualization and rendering logic
├── experiment_forces.py    # Simulation scenarios involving external forces
├── experiment_inertial.py  # Simulation scenarios for inertial motion and gravity
└── test.py                 # Unit tests for the simulation model
