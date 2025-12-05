import numpy as np
import matplotlib.pyplot as plt

#
# ============================================================================
# Name: Nelson Enoh Andrew
# ============================================================================
# PART B: Damped Least-Squares with Background Model
# ============================================================================

# Step 1: Load the data
G = np.loadtxt('G.txt')
dobs = np.loadtxt('dobs.txt').flatten()

print("="*70)
print("RAY TOMOGRAPHY WITH BACKGROUND MODEL")
print("="*70)
print(f"G matrix shape: {G.shape}")
print(f"dobs vector shape: {dobs.shape}")
print(f"Number of rays (N): {G.shape[0]}")
print(f"Number of slowness parameters (M): {G.shape[1]}")

# ============================================================================
# Step 2: Compute a suitable background model (m0)
# ============================================================================

print("\n" + "="*70)
print("STEP 1: Computing Background Model")
print("="*70)

# Method 1: Simple average slowness (most common approach)
# Estimate from average travel time / average path length
average_traveltime = np.mean(dobs)
average_path_length = np.mean(np.sum(G, axis=1))  # Average ray path length
m0_average = average_traveltime / average_path_length

# Method 2: Least-squares without damping (undamped solution)
# This gives a rough estimate
GTG = G.T @ G
GTd = G.T @ dobs
try:
    m0_lstsq = np.linalg.solve(GTG, GTd)
    m0_from_lstsq = np.mean(m0_lstsq)
except:
    m0_from_lstsq = m0_average

# Method 3: Use heavily damped solution (very smooth)
theta_heavy = 10.0
A_heavy = GTG + (theta_heavy**2) * np.eye(G.shape[1])
m0_damped = np.linalg.solve(A_heavy, GTd)
m0_from_heavy_damping = np.mean(m0_damped)

print(f"\nBackground model estimates:")
print(f"  Method 1 (average): m0 = {m0_average:.6f} ms/m")
print(f"  Method 2 (from undamped): m0 = {m0_from_lstsq:.6f} ms/m")
print(f"  Method 3 (heavy damping): m0 = {m0_from_heavy_damping:.6f} ms/m")

# Choose the background model (using average is most stable)
m0_value = m0_average
print(f"\n>>> SELECTED Background model: m0 = {m0_value:.6f} ms/m (constant)")

# Create background model vector (all blocks have same slowness)
m0 = np.ones(G.shape[1]) * m0_value

# ============================================================================
# Step 3: Compute data residuals relative to background
# ============================================================================

print("\n" + "="*70)
print("STEP 2: Computing Data Residuals (delta_d)")
print("="*70)

# Predicted data from background model
d_background = G @ m0

# Data residuals (what the background model doesn't explain)
delta_d = dobs - d_background

print(f"\nData residuals statistics:")
print(f"  Mean residual: {np.mean(delta_d):.6f} ms")
print(f"  Std residual: {np.std(delta_d):.6f} ms")
print(f"  Min residual: {np.min(delta_d):.6f} ms")
print(f"  Max residual: {np.max(delta_d):.6f} ms")
print(f"  RMS residual: {np.sqrt(np.mean(delta_d**2)):.6f} ms")

# ============================================================================
# Step 4: Solve for perturbations using damped least-squares
# ============================================================================

print("\n" + "="*70)
print("STEP 3: Solving for Perturbations (delta_m)")
print("="*70)

# Test multiple damping values
damping_values = np.logspace(-3, 2, 50)

chi2_values = []
rms_residuals = []
perturbation_solutions = []
full_solutions = []

print("\nTesting damping parameters...")
print(f"{'theta':>10s} {'chi2':>12s} {'RMS':>12s} {'||delta_m||':>12s}")
print("-" * 50)

for theta in damping_values:
    # Solve for perturbations: delta_m = [G^T G + theta^2 I]^-1 G^T delta_d
    A = GTG + (theta**2) * np.eye(G.shape[1])
    
    try:
        delta_m = np.linalg.solve(A, G.T @ delta_d)
    except:
        delta_m = np.linalg.lstsq(A, G.T @ delta_d, rcond=None)[0]
    
    delta_m = delta_m.flatten()
    perturbation_solutions.append(delta_m)
    
    # Full solution: m = m0 + Δm
    m_full = m0 + delta_m
    full_solutions.append(m_full)
    
    # Predicted data from full model
    dpred = G @ m_full
    
    # Residuals
    residuals = dobs - dpred
    
    # Chi-squared
    sigma = 0.01 * np.abs(dobs)
    sigma[sigma == 0] = 1e-10
    chi2 = np.sum((residuals / sigma)**2)
    chi2_values.append(chi2)
    
    # RMS residual
    rms = np.sqrt(np.mean(residuals**2))
    rms_residuals.append(rms)
    
    # Norm of perturbation
    delta_m_norm = np.linalg.norm(delta_m)
    
    if len(chi2_values) % 10 == 1:  # Print every 10th
        print(f"{theta:10.4f} {chi2:12.4f} {rms:12.6f} {delta_m_norm:12.6f}")

chi2_values = np.array(chi2_values)
rms_residuals = np.array(rms_residuals)

# ============================================================================
# Step 5: Find optimal damping (knee of L-curve)
# ============================================================================

print("\n" + "="*70)
print("STEP 4: Finding Optimal Damping")
print("="*70)

# Find knee using second derivative of log-log curve
log_chi2 = np.log10(chi2_values)
d2_chi2 = np.diff(log_chi2, 2)
knee_idx = np.argmax(np.abs(d2_chi2)) + 1

optimal_theta = damping_values[knee_idx]
optimal_delta_m = perturbation_solutions[knee_idx]
optimal_m = full_solutions[knee_idx]
optimal_chi2 = chi2_values[knee_idx]
optimal_rms = rms_residuals[knee_idx]

print(f"\nOptimal damping parameter: theta = {optimal_theta:.6f}")
print(f"Chi-squared: {optimal_chi2:.4f}")
print(f"RMS residual: {optimal_rms:.6f} ms")
print(f"Norm of perturbations: {np.linalg.norm(optimal_delta_m):.6f}")

# ============================================================================
# Step 6: Create comprehensive plots
# ============================================================================

# Create figure with 4 subplots
fig = plt.figure(figsize=(16, 12))
plt.subplots_adjust(hspace=0.35, wspace=0.3)

# Plot 1: Damping test - Chi-squared
ax1 = plt.subplot(2, 3, 1)
ax1.loglog(damping_values, chi2_values, 'b-', linewidth=2)
ax1.loglog(optimal_theta, optimal_chi2, 'ro', markersize=10, 
          label=f'Optimal (theta={optimal_theta:.4f})')
ax1.set_xlabel('Damping Parameter theta', fontsize=11)
ax1.set_ylabel('chi-squared', fontsize=11)
ax1.set_title('Damping Test: chi-squared', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: Damping test - RMS residual
ax2 = plt.subplot(2, 3, 2)
ax2.loglog(damping_values, rms_residuals, 'g-', linewidth=2)
ax2.loglog(optimal_theta, optimal_rms, 'ro', markersize=10,
          label=f'Optimal (theta={optimal_theta:.4f})')
ax2.set_xlabel('Damping Parameter theta', fontsize=11)
ax2.set_ylabel('RMS Residual (ms)', fontsize=11)
ax2.set_title('Damping Test: RMS Residual', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Plot 3: L-curve (model norm vs data misfit)
ax3 = plt.subplot(2, 3, 3)
model_norms = [np.linalg.norm(dm) for dm in perturbation_solutions]
ax3.loglog(model_norms, rms_residuals, 'b-', linewidth=2)
ax3.loglog(np.linalg.norm(optimal_delta_m), optimal_rms, 'ro', 
          markersize=10, label='Optimal')
ax3.set_xlabel('||Perturbation|| (L2 norm)', fontsize=11)
ax3.set_ylabel('RMS Residual (ms)', fontsize=11)
ax3.set_title('L-Curve', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Plot 4: Background model
ax4 = plt.subplot(2, 3, 4)
m0_grid = m0.reshape(4, 4)
im4 = ax4.imshow(m0_grid, cmap='RdYlBu_r', interpolation='nearest', 
                origin='upper', extent=[0, 40, 40, 0])
for i in range(4):
    for j in range(4):
        ax4.text(j*10 + 5, i*10 + 5, f'{m0_grid[i, j]:.3f}',
                ha="center", va="center", color="black", fontsize=10,
                fontweight='bold', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.7, edgecolor='none'))
ax4.set_xlabel('Distance (m)', fontsize=11)
ax4.set_ylabel('Distance (m)', fontsize=11)
ax4.set_title(f'Background Model (m0)\nConstant: {m0_value:.4f} ms/m\n[Reference/Average State]', 
             fontsize=11, fontweight='bold')
ax4.set_xticks(np.arange(0, 41, 10))
ax4.set_yticks(np.arange(0, 41, 10))
ax4.grid(True, color='black', linewidth=1.5)
cbar4 = plt.colorbar(im4, ax=ax4)
cbar4.set_label('Slowness (ms/m)', fontsize=10)

# Plot 5: Perturbations (Δm)
ax5 = plt.subplot(2, 3, 5)
delta_m_grid = optimal_delta_m.reshape(4, 4)
max_abs = np.max(np.abs(delta_m_grid))
im5 = ax5.imshow(delta_m_grid, cmap='RdBu_r', interpolation='nearest',
                origin='upper', extent=[0, 40, 40, 0],
                vmin=-max_abs, vmax=max_abs)
for i in range(4):
    for j in range(4):
        value = delta_m_grid[i, j]
        color = 'white' if abs(value) > max_abs*0.5 else 'black'
        ax5.text(j*10 + 5, i*10 + 5, f'{value:.3f}',
                ha="center", va="center", color=color, fontsize=10,
                fontweight='bold')
ax5.set_xlabel('Distance (m)', fontsize=11)
ax5.set_ylabel('Distance (m)', fontsize=11)
ax5.set_title(f'Perturbations (delta_m) - theta = {optimal_theta:.4f}\n[Red=Slower, Blue=Faster than background]', 
             fontsize=11, fontweight='bold')
ax5.set_xticks(np.arange(0, 41, 10))
ax5.set_yticks(np.arange(0, 41, 10))
ax5.grid(True, color='black', linewidth=1.5)
cbar5 = plt.colorbar(im5, ax=ax5)
cbar5.set_label('Perturbation (ms/m)\n← Faster | Slower →', fontsize=9)

# Plot 6: Final model (m0 + Δm)
ax6 = plt.subplot(2, 3, 6)
m_final_grid = optimal_m.reshape(4, 4)
im6 = ax6.imshow(m_final_grid, cmap='RdYlBu_r', interpolation='nearest',
                origin='upper', extent=[0, 40, 40, 0])
for i in range(4):
    for j in range(4):
        ax6.text(j*10 + 5, i*10 + 5, f'{m_final_grid[i, j]:.3f}',
                ha="center", va="center", color="black", fontsize=10,
                fontweight='bold', bbox=dict(boxstyle='round',
                facecolor='white', alpha=0.7, edgecolor='none'))
ax6.set_xlabel('Distance (m)', fontsize=11)
ax6.set_ylabel('Distance (m)', fontsize=11)
ax6.set_title(f'Final Model (m0 + delta_m)\nchi2={optimal_chi2:.2f}, RMS={optimal_rms:.4f} ms\n[Red=High slowness/SLOW, Blue=Low slowness/FAST]',
             fontsize=10, fontweight='bold')
ax6.set_xticks(np.arange(0, 41, 10))
ax6.set_yticks(np.arange(0, 41, 10))
ax6.grid(True, color='black', linewidth=1.5)
cbar6 = plt.colorbar(im6, ax=ax6)
cbar6.set_label('Slowness (ms/m)\n← FAST | SLOW →', fontsize=9)

plt.tight_layout()
plt.savefig('background_model_solution.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# Additional visualization: Color interpretation legend
# ============================================================================

# Create a separate figure explaining the color scales
fig_legend, axes = plt.subplots(1, 2, figsize=(14, 5))

# Explanation for Perturbations (RdBu_r colormap)
ax_pert = axes[0]
ax_pert.text(0.5, 0.95, 'PERTURBATIONS COLOR GUIDE', 
            ha='center', va='top', fontsize=14, fontweight='bold',
            transform=ax_pert.transAxes)

pert_text = """
Colormap: Red-White-Blue (Diverging)

RED (Positive values):
   - Higher slowness than background
   - SLOWER seismic velocity
   - Anomalously slow zones
   - Examples: fractured rock, sediments,
     fluid-filled areas

WHITE (Near zero):
   - No deviation from background
   - Material at reference velocity
   - No anomaly detected

BLUE (Negative values):
   - Lower slowness than background  
   - FASTER seismic velocity
   - Anomalously fast zones
   - Examples: competent bedrock,
     dense rock, intact formations
"""

ax_pert.text(0.05, 0.85, pert_text, ha='left', va='top', fontsize=11,
            transform=ax_pert.transAxes, family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
ax_pert.axis('off')

# Explanation for Final Model (RdYlBu_r colormap)
ax_final = axes[1]
ax_final.text(0.5, 0.95, 'FINAL MODEL COLOR GUIDE',
             ha='center', va='top', fontsize=14, fontweight='bold',
             transform=ax_final.transAxes)

final_text = """
Colormap: Red-Yellow-Blue (Sequential)

RED/DARK RED (High values):
   - HIGH slowness values
   - LOW seismic velocity (SLOW)
   - Seismic waves travel slowly
   - Examples: soft rock, unconsolidated
     sediments, weathered zones

YELLOW/LIGHT COLORS (Medium values):
   - MEDIUM slowness values
   - MODERATE seismic velocity
   - Average/typical material
   - Near background reference

LIGHT BLUE/BLUE (Low values):
   - LOW slowness values
   - HIGH seismic velocity (FAST)
   - Seismic waves travel quickly
   - Examples: hard rock, granite,
     limestone, competent formations

Remember: Slowness = 1/Velocity
          (inverse relationship!)
"""

ax_final.text(0.05, 0.85, final_text, ha='left', va='top', fontsize=11,
             transform=ax_final.transAxes, family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
ax_final.axis('off')

plt.tight_layout()
plt.savefig('color_interpretation_guide.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# Step 7: Summary and comparison
# ============================================================================

print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)

print("\nBackground Model (m0):")
print(f"  Constant value: {m0_value:.6f} ms/m")
print(f"  Grid shape: {m0_grid.shape}")

print("\nPerturbations (delta_m):")
print(f"  Min perturbation: {np.min(optimal_delta_m):.6f} ms/m")
print(f"  Max perturbation: {np.max(optimal_delta_m):.6f} ms/m")
print(f"  Mean perturbation: {np.mean(optimal_delta_m):.6f} ms/m")
print(f"  Std perturbation: {np.std(optimal_delta_m):.6f} ms/m")
print(f"  L2 norm: {np.linalg.norm(optimal_delta_m):.6f}")

print("\nFinal Model (m0 + delta_m):")
print(f"  Min slowness: {np.min(optimal_m):.6f} ms/m")
print(f"  Max slowness: {np.max(optimal_m):.6f} ms/m")
print(f"  Mean slowness: {np.mean(optimal_m):.6f} ms/m")
print(f"  Std slowness: {np.std(optimal_m):.6f} ms/m")

print("\nFit Quality:")
print(f"  Chi-squared: {optimal_chi2:.4f}")
print(f"  RMS residual: {optimal_rms:.6f} ms")
print(f"  Optimal damping: {optimal_theta:.6f}")

# Compute final residuals
dpred_final = G @ optimal_m
residuals_final = dobs - dpred_final

print(f"\nResidual Statistics:")
print(f"  Min residual: {np.min(residuals_final):.6f} ms")
print(f"  Max residual: {np.max(residuals_final):.6f} ms")
print(f"  Mean residual: {np.mean(residuals_final):.6f} ms")
print(f"  Std residual: {np.std(residuals_final):.6f} ms")

# ============================================================================
# Step 8: Save results
# ============================================================================

print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

np.savetxt('background_model.txt', m0, fmt='%.8f',
          header=f'Background model (constant m0 = {m0_value:.8f} ms/m)')

np.savetxt('perturbations.txt', optimal_delta_m, fmt='%.8f',
          header=f'Perturbations from background (theta = {optimal_theta:.8f})')

np.savetxt('final_model_with_background.txt', optimal_m, fmt='%.8f',
          header=f'Final model = m0 + delta_m (theta = {optimal_theta:.8f})')

np.savetxt('residuals_with_background.txt', residuals_final, fmt='%.8f',
          header='Residuals (dobs - dpred) in ms')

print("\nFiles saved:")
print("  - background_model.txt")
print("  - perturbations.txt")
print("  - final_model_with_background.txt")
print("  - residuals_with_background.txt")
print("  - background_model_solution.png")
print("  - color_interpretation_guide.png")

print("\n" + "="*70)
print("COLOR INTERPRETATION SUMMARY")
print("="*70)
print("\nPERTURBATIONS (Red-White-Blue):")
print("  RED    = Slower than background (positive perturbation)")
print("  WHITE  = No deviation from background")
print("  BLUE   = Faster than background (negative perturbation)")
print("\nFINAL MODEL (Red-Yellow-Blue):")
print("  RED    = High slowness = LOW velocity = SLOW zones")
print("  YELLOW = Medium slowness = MODERATE velocity")
print("  BLUE   = Low slowness = HIGH velocity = FAST zones")
print("\nREMEMBER: Slowness = 1/Velocity (inverse relationship!)")

print("\n" + "="*70)
print("LESSON: With appropriate background model, optimum damping")
print("also produces an appropriate data fit!")
print("="*70)