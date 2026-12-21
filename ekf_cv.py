"""
Extended Kalman Filter (EKF) solution with a constant velocity model
for Decawave UWB range measurements. The position estimation is made in 2D.

State:        x = [px, py, vx, vy]^T. (position [m] and velocity [m/s])
Motion model: p_k = p_{k-1} + v_{k-1} * dt,  v_k = v_{k-1}  (+ random acceleration)
Measurement:  r_i = sqrt((px - ax_i)^2 + (py - ay_i)^2) + v,  v ~ N(0, R)

Each row of the data file is one epoch.
Decawave format with 'les' command is used.
Example:
CD37[0.00,0.00,0.00]=2.80 1495[0.00,3.99,0.00]=2.74 592F[5.00,0.00,0.00]=3.60 5B01[5.00,3.99,0.00]=3.70 le_us=3387 est[1.90,1.96,0.15,91]

CD37: anchor ID
[0.00,0.00,0.00]: anchor coordinates
=2.80: measured range between anchor and tag
est[1.90,1.96,0.15,91]: Decawave's own position estimate and quality indicator

The file has no timestamps, so a constant epoch interval DT is assumed.
"""

import numpy as np
import matplotlib.pyplot as plt

DATA_FILE = "decawavedatamoving_uwb.txt"
# DATA_FILE = "decawavedatafloor.txt"

# --- Filter tuning ---------------------------------------------------------
DT = 0.1             # time between epochs [s] (10 Hz update rate)
SIGMA_RANGE = 0.10   # std of a range measurement [m]
SIGMA_ACCEL = 0.10    # std of random acceleration [m/s^2]

# State transition matrix 4x4: position += velocity * dt
F = np.array([[1, 0, DT, 0],
              [0, 1, 0, DT],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])

# Process noise 4x4 (white noise acceleration model)
q = SIGMA_ACCEL**2
Q = q * np.array([[DT**4 / 4, 0,         DT**3 / 2, 0        ],
                  [0,         DT**4 / 4, 0,         DT**3 / 2],
                  [DT**3 / 2, 0,         DT**2,     0        ],
                  [0,         DT**3 / 2, 0,         DT**2    ]])

x = np.array([[1.0], [1.0], [0.0], [0.0]])   # initial state guess 4x1
P = np.diag([10.0**2, 10.0**2, 1.0**2, 1.0**2])  # initial covariance


def parse_row(row):
    # Parse row and return
    # - anchor coordinates (Nx2),
    # - ranges (Nx1) and
    # - the Decawave estimate."""
    anchors = []
    ranges = []
    decawave_est = None
    for p in row.split():
        if p.startswith("le_us"):
            # omit this
            continue
        elif p.startswith("est"):
            # est[1.90,1.96,0.15,91]
            # decawave solution
            values = p[p.find('[') + 1 : p.find(']')].split(',')
            decawave_est = (float(values[0]), float(values[1]))
        else:
            # 1495[0.00,3.99,0.00]=2.74
            # anchor coordinates and measured range
            # Find positions of the brackets
            start = p.find('[') + 1  # first character after '['
            end = p.find(']')        # position of ']'

            # Take the text between the brackets: '0.00,3.99,0.00'
            coord_text = p[start:end]

            # Split it at commas: ['0.00', '3.99', '0.00']
            coords = coord_text.split(',')

            # Anchor x and y as numbers
            # (z is not needed in 2D)
            anchor_x = float(coords[0])
            anchor_y = float(coords[1])
            anchors.append([anchor_x, anchor_y])

            # Measured range is after '=': '2.74'
            range_text = p[p.find('=') + 1 :]
            ranges.append([float(range_text)])
    return np.array(anchors), np.array(ranges), decawave_est


# lists for plotting
x_ekf, y_ekf = [], []   # EKF position estimate (x, y) of every epoch
x_dw, y_dw = [], []     # Decawave's own position estimate for comparison

with open(DATA_FILE, "r") as file:
    for row in file:
        row = row.strip()
        if not row:
            continue

        anchors, measured_ranges, decawave_est = parse_row(row)
        if decawave_est is not None:
            x_dw.append(decawave_est[0])
            y_dw.append(decawave_est[1])

        # 1. Prediction
        # Move the position by using the current velocity
        x = F @ x
        # Predict uncertainty: move old P forward and add model noise Q
        P = F @ P @ F.T + Q

        # 2. Update
        # Without measurements the prediction alone is the estimate.
        if len(measured_ranges) > 0:
            # Predicted ranges h(x) from the predicted position to every anchor
            diff = x[:2].T - anchors                                        # Nx2
            predicted_ranges = np.linalg.norm(diff, axis=1).reshape(-1, 1)  # Nx1

            # Jacobian of h(x) (Nx4): unit vectors for position,
            # zeros for velocity because range does not depend on velocity
            H = np.zeros((len(measured_ranges), 4))
            H[:, :2] = diff / predicted_ranges

            # Update measurement noise.
            R = np.eye(len(measured_ranges)) * SIGMA_RANGE**2  # NxN

            # observed minus predicted
            y = measured_ranges - predicted_ranges         # innovation Nx1
            S = H @ P @ H.T + R                            # innovation covariance
            K = P @ H.T @ np.linalg.inv(S)                 # Kalman gain 4xN

            # Correct the predicted state with the weighted range error
            x = x + K @ y

            # Update uncertainty: the measurement reduces P
            P = (np.eye(4) - K @ H) @ P

        # Save the EKF position of this epoch to the list for plotting
        x_ekf.append(x[0, 0])
        y_ekf.append(x[1, 0])

# plot the results
plt.plot(x_dw, y_dw, 'r.', label="Decawave estimate")
plt.plot(x_ekf, y_ekf, 'b.-', label="EKF (constant velocity)")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.show()
