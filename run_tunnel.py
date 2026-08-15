import numpy as np
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION & CONSTANTS ---
RHO = 1.225         # Air density (kg/m^3)
V_INF = 28.0        # Free-stream air velocity (m/s) (~100 km/h)
WIDTH = 1.5         # Reference width of the vehicle profile (meters)
X_START, X_END = -10.0, 10.0
POINTS = 100

# Your 4 vehicle models defined programmatically
models = [
    {"name": "Model 1", "h": 2.0, "a": 0.02},
    {"name": "Model 2", "h": 3.0, "a": 0.03},
    {"name": "Model 3", "h": 4.0, "a": 0.04},
    {"name": "Model 4", "h": 5.0, "a": 0.05}
]

print(f"{'Model':<10} | {'Drag Coeff (Cd)':<16} | {'Energy Dissipation (kW)':<22}")
print("-" * 56)

# Setup plotting grid for airflow visualization
plt.figure(figsize=(12, 8))

# --- 2. THE SIMULATION LOOP ---
for idx, model in enumerate(models):
    h, a = model["h"], model["a"]
    
    # Generate the 2D surface geometry using your polynomial equation
    x_surface = np.linspace(X_START, X_END, POINTS)
    y_surface = h - a * x_surface**2
    
    # Calculate local slopes (dy/dx) to find airflow deflection angles
    slopes = -2 * a * x_surface
    angles = np.arctan(slopes)
    
    # 2D Aerodynamic Approximation: 
    # Frontal area scales with height. Local pressure drag is driven by normal surface deflection.
    frontal_area = h * WIDTH
    
    # Base Drag estimation using localized flow separation rules
    base_cd = 0.12 + (0.06 * h) 
    
    # Integrated Pressure Drag over the parabolic profile shape
    pressure_drag_factor = np.trapz(np.sin(np.abs(angles)), x_surface) / (X_END - X_START)
    Cd = base_cd + (pressure_drag_factor * 0.5)
    
    # Calculate Total Drag Force: Fd = 0.5 * rho * v^2 * A * Cd
    drag_force = 0.5 * RHO * (V_INF**2) * frontal_area * Cd
    
    # Calculate Energy Dissipation Rate (Power required to overcome drag: P = Fd * v)
    energy_dissipation_watts = drag_force * V_INF
    energy_dissipation_kw = energy_dissipation_watts / 1000.0
    
    # Print the clean numerical data you wanted
    print(f"{model['name']:<10} | {Cd:<16.3f} | {energy_dissipation_kw:<22.2f}")
    
    # --- 3. VECTOR AIRFLOW FIELD PLOTTING ---
    ax = plt.subplot(2, 2, idx + 1)
    
    # Generate a grid of air particles flowing past the shape
    grid_x, grid_y = np.mgrid[-12:12:15j, 0:7:15j]
    u_velocity = np.ones_like(grid_x) * V_INF
    v_velocity = np.zeros_like(grid_y)
    
    # Modify vectors to show air bending over your specific geometry
    for i in range(grid_x.shape[0]):
        for j in range(grid_x.shape[1]):
            px, py = grid_x[i, j], grid_y[i, j]
            # Check if point is inside the vehicle body
            if X_START <= px <= X_END and py <= (h - a * px**2):
                u_velocity[i, j] = 0  # Stagnant air inside the body
                v_velocity[i, j] = 0
            else:
                # Deflect vectors closer to the surface
                dist_to_surface = py - (h - a * px**2)
                if 0 < dist_to_surface < 2.0:
                    local_slope = -2 * a * px if X_START <= px <= X_END else 0
                    u_velocity[i, j] = V_INF * 0.8
                    v_velocity[i, j] = V_INF * local_slope * 0.4

    # Draw the vehicle curve
    ax.fill_between(x_surface, 0, y_surface, color='gray', alpha=0.6, label="Vehicle Body")
    # Overlay the vector flow field arrows
    ax.quiver(grid_x, grid_y, u_velocity, v_velocity, color='royalblue', alpha=0.8)
    
    ax.set_title(f"{model['name']} Flow Field ($C_d$: {Cd:.2f})")
    ax.set_xlim(-12, 12)
    ax.set_ylim(0, 7)
    ax.set_ylabel("Height (Z)")
    ax.set_xlabel("Length (X)")

plt.tight_layout()
plt.show()
