import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lstsq


# ============================================================================
#Name: Nelson Enoh Andrew
# ============================================================================ 
# PART A: Damped Least-Squares Inversion
# ============================================================================  



# Step 1: Load the data
G = np.loadtxt('G.txt')  # Fréchet derivatives matrix (N x M)
dobs = np.loadtxt('dobs.txt')  # Observed travel times (N x 1)

print(f"G matrix shape: {G.shape}")
print(f"dobs vector shape: {dobs.shape}")
print(f"Number of rays (N): {G.shape[0]}")
print(f"Number of slowness parameters (M): {G.shape[1]}")

# Step 2: Define damping values to test
# Test a range of damping parameters (theta)
damping_values = np.logspace(-3, 2, 50)  # From 0.001 to 100

# Step 3: Storage for results
chi2_values = []
rms_residuals = []
solutions = []

# Step 4: Loop through damping values and compute solutions
for theta in damping_values:
    # Compute damped least-squares solution
    # m = [G^T G + theta^2 I]^-1 G^T dobs
    
    GTG = G.T @ G  # G^T G
    GTd = G.T @ dobs  # G^T dobs
    
    # Add damping to diagonal
    I = np.eye(G.shape[1])  # Identity matrix (M x M)
    A = GTG + (theta**2) * I
    
    # Solve the system
    try:
        m = np.linalg.solve(A, GTd)
    except np.linalg.LinAlgError:
        # If solve fails, use lstsq as backup
        m = np.linalg.lstsq(A, GTd, rcond=None)[0]
    
    # Ensure m is 1D array
    m = m.flatten() #flatten help ensure m is 1D array
    solutions.append(m)
    
    # Compute predicted data
    dpred = G @ m
    
    # Compute residuals
    residuals = dobs - dpred
    
    # Compute chi-squared (weighted by measurement uncertainty)
    # Relative standard deviation = 1%, so std = 0.01 * dobs
    sigma = 0.01 * np.abs(dobs)
    sigma[sigma == 0] = 1e-10  # Avoid division by zero
    chi2 = np.sum((residuals / sigma)**2)
    chi2_values.append(chi2)
    
    # Compute RMS residual
    rms = np.sqrt(np.mean(residuals**2))
    rms_residuals.append(rms)
    
    print(f"theta = {theta:8.4f}, chi2 = {chi2:10.4f}, RMS = {rms:8.6f}")

# Step 5: Find the knee of the curve (L-curve analysis)
# The optimal damping is often at the "knee" where chi2 stops decreasing rapidly
chi2_values = np.array(chi2_values)
rms_residuals = np.array(rms_residuals)

# Simple knee detection: find maximum curvature
# Normalize for better visualization
log_chi2 = np.log10(chi2_values)
log_damping = np.log10(damping_values)

# Find the knee using second derivative
d2_chi2 = np.diff(log_chi2, 2)
knee_idx = np.argmax(np.abs(d2_chi2)) + 1

optimal_theta = damping_values[knee_idx]
optimal_m = solutions[knee_idx]
optimal_chi2 = chi2_values[knee_idx]
optimal_rms = rms_residuals[knee_idx]

print("\n" + "="*60)
print(f"OPTIMAL SOLUTION (at knee):")
print(f"Optimal damping parameter theta = {optimal_theta:.6f}")
print(f"chi-squared = {optimal_chi2:.4f}")
print(f"RMS residual = {optimal_rms:.6f} ms")
print("="*60)

# Step 6: Plot damping test (L-curve)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot chi-squared vs damping
ax1.loglog(damping_values, chi2_values, 'b-', linewidth=2, label='chi-squared values')
ax1.loglog(optimal_theta, optimal_chi2, 'ro', markersize=10, 
           label=f'Optimal (theta={optimal_theta:.4f})')
ax1.set_xlabel('Damping Parameter theta', fontsize=12)
ax1.set_ylabel('chi-squared', fontsize=12)
ax1.set_title('Damping Test: chi-squared vs Damping Parameter', fontsize=14)
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot RMS residual vs damping
ax2.loglog(damping_values, rms_residuals, 'g-', linewidth=2, label='RMS residual')
ax2.loglog(optimal_theta, optimal_rms, 'ro', markersize=10,
           label=f'Optimal (theta={optimal_theta:.4f})')
ax2.set_xlabel('Damping Parameter theta', fontsize=12)
ax2.set_ylabel('RMS Residual (ms)', fontsize=12)
ax2.set_title('Damping Test: RMS Residual vs Damping Parameter', fontsize=14)
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('damping_test.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 7: Visualize the optimal solution as a 2D model
# Reshape the solution vector into 4x4 grid (16 blocks)
m_grid = optimal_m.reshape(4, 4)

# Create figure for the slowness model
fig, ax = plt.subplots(1, 1, figsize=(8, 7))

# Plot the slowness values with color coding
im = ax.imshow(m_grid, cmap='RdYlBu_r', interpolation='nearest', 
               origin='upper', extent=[0, 40, 40, 0])

# Add text labels with values in each box
for i in range(4):
    for j in range(4):
        value = m_grid[i, j]
        text = ax.text(j*10 + 5, i*10 + 5, f'{value:.3f}',
                      ha="center", va="center", color="black", 
                      fontsize=11, fontweight='bold',
                      bbox=dict(boxstyle='round', facecolor='white', 
                               alpha=0.7, edgecolor='none'))

# Formatting
ax.set_xlabel('Distance (m)', fontsize=12)
ax.set_ylabel('Distance (m)', fontsize=12)
ax.set_title(f'Optimal Slowness Model\n(theta = {optimal_theta:.4f}, chi2 = {optimal_chi2:.2f}, RMS = {optimal_rms:.4f} ms)', 
             fontsize=14, fontweight='bold')

# Add colorbar
cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
cbar.set_label('Slowness (ms/m)', fontsize=12)

# Add grid lines
ax.set_xticks(np.arange(0, 41, 10))
ax.set_yticks(np.arange(0, 41, 10))
ax.grid(True, color='black', linewidth=1.5)

plt.tight_layout()
plt.savefig('optimal_slowness_model.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 8: Print final statistics
print("\nOptimal Slowness Parameters (m):")
print(optimal_m)
print("\nReshaped as 4x4 grid:")
print(m_grid)

# Compute final predicted data and residuals
dpred_optimal = G @ optimal_m
residuals_optimal = dobs - dpred_optimal

print(f"\nResidual Statistics:")
print(f"  Min residual: {np.min(residuals_optimal):.6f} ms")
print(f"  Max residual: {np.max(residuals_optimal):.6f} ms")
print(f"  Mean residual: {np.mean(residuals_optimal):.6f} ms")
print(f"  Std residual: {np.std(residuals_optimal):.6f} ms")

# Save results
np.savetxt('optimal_slowness.txt', optimal_m, fmt='%.8f', 
           header=f'Optimal slowness parameters (theta={optimal_theta:.6f})')
np.savetxt('residuals.txt', residuals_optimal, fmt='%.8f', 
           header='Residuals (dobs - dpred) in ms')