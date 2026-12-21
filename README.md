# 2D Particle Physics Simulation

A modular 2D particle-based physics simulation built from scratch in Python using only the standard library. Developed as part of an Electrical Engineering course at Chalmers University of Technology, the project models Newtonian dynamics, vector mathematics, and real-time graphical rendering with a clean separation between physics logic, visualization, and experiments.

## Features
- **Custom 2D Vector Math (`Vec`):** Supports operator overloading (`+`, `-`, scalar multiplication), Euclidean norm calculation, and dot products.
- **Newtonian Particle Dynamics (`Particle`):** Implements mass, position, velocity, radius, inertial movement, force application ($\vec{a} = \vec{F}/m$), and bounding-box calculation.
- **Force Modeling:** Includes a configurable constant gravitational field (`constant_gravitational_field`).
- **Real-Time 2D Visualization (`tkinter`):** Maps mathematical simulation coordinates (centered origin, upward y-axis) to canvas pixel coordinates on an 800×600 window.
- **Unit Test Suite:** Includes automated tests (`test.py`) verifying vector operations, particle dynamics, and coordinate transformations.

## Project Structure
```text
.
├── model.py                # Vec and Particle classes, dot product, and force functions
├── view.py                 # Tkinter canvas setup, coordinate transforms, and main simulation loop
├── experiment_forces.py    # 20 particles initialized in a ring under a constant gravitational field
├── experiment_inertial.py  # Inertial motion simulation (force-free)
└── test.py                 # Unit tests for the simulation components
```

## Getting Started

### Prerequisites
- Python 3.x (no external packages required — uses only standard library modules `tkinter`, `math`, and `time`)

### Running the Simulation
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<ditt-användarnamn>/<ditt-repo-namn>.git
   cd <ditt-repo-namn>
   ```
2. Run the gravitational field experiment:
   ```bash
   python experiment_forces.py
   ```
   *(On macOS/Linux, use `python3` instead of `python`.)*

3. Run the unit tests:
   ```bash
   python test.py
   ```

## Example Experiment
In `experiment_forces.py`, 20 particles are arranged in a circle with initial velocities directed toward the center and subjected to a constant downward gravitational field (`g = 10`, `timestep = 0.005`), demonstrating parabolic trajectories under uniform acceleration.

## Tech Stack
- **Language:** Python 3
- **Graphics:** Tkinter
- **Version Control:** Git / GitHub
