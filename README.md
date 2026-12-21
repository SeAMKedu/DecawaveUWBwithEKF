[![DOI](https://zenodo.org/badge/github/1505296907.svg)](https://doi.org/10.5281/zenodo.25484652)

# Position estimation from Decawave UWB ranges with an Extended Kalman Filter

This repository shows how the position of an UWB tag can be estimated from the raw range measurements by using an Extended Kalman Filter (EKF).

This method can be used, for example, to estimate the position of a mobile robot. Since the mobile robot moves on the floor the position estimation can be made in 2D. Using 2D solution is beneficial since there are fewer unknowns to estimate. In addition, the anchors are usually mounted at about the same height, which gives a poor geometry in the vertical direction. In a 3D solution the height would be noisy and its error would also leak into the horizontal position.

The example data was collected from the tag of a Decawave MDEK1001 (DWM1001) UWB system with the `les` command, which prints the anchor positions, the measured ranges and the Decawave position estimate.

This is a follow-up to the tutorial [DecawaveUWBwithPython](https://github.com/SeAMKedu/DecawaveUWBwithPython), which explains
- how to set up the Decawave system and collect the raw range data with the `les` command,
- the format of the data file,
- how the position is calculated with the least-squares method.

These topics are not repeated here.

## Files

| File | Description |
|------|-------------|
| [ekf_cv.py](ekf_cv.py) | EKF with a constant velocity model |
| [decawavedatafloor.txt](decawavedatafloor.txt) | Static tag, 70 epochs (same data as in the earlier tutorial) |
| [decawavedatamoving_uwb.txt](decawavedatamoving_uwb.txt) | Moving tag, 3630 epochs |

One row of a data file contains the anchor coordinates, the measured ranges and the position estimated by the Decawave system:

```
9D84[0.00,2.00,0.00]=0.83 14A6[0.00,0.00,0.00]=1.19 1B95[2.00,2.00,0.00]=1.73 1539[2.00,0.00,0.00]=1.99 le_us=3936 est[0.32,1.11,-0.08,61]
```

In the moving data the four anchors are at the corners of a 2 m × 2 m area.

## Running the program

```
pip install numpy matplotlib
python ekf_cv.py
```

The data file is selected with `DATA_FILE` at the beginning of `ekf_cv.py`.

## EKF solution

The least-squares solution calculates the position from the ranges of one epoch only. Every epoch is independent, so the noise of the range measurements goes directly to the position.

A Kalman filter predicts the position with a **motion model** and corrects the prediction with the **measurements**.

Both have an uncertainty, and the filter weights them according to their uncertainties. The EKF gives a smoother track than the least-squares solution. Because the range measurement is a nonlinear function of the position, the measurement model is linearized at each epoch. This is the *extended* Kalman filter.

## State and motion model

The state contains the position and velocity of the tag:

```math
\mathbf{x} = \begin{bmatrix} p_x & p_y & v_x & v_y \end{bmatrix}^T
```

The constant velocity model assumes that the velocity stays the same between epochs and the position changes by velocity × time step $`\Delta t`$:

```math
\mathbf{x}_k = \mathbf{F}\,\mathbf{x}_{k-1},
\qquad
\mathbf{F} =
\begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
```

In reality the tag accelerates and turns. This is modeled as random acceleration with standard deviation `SIGMA_ACCEL`, which gives the process noise covariance $`\mathbf{Q}`$ (see `Q` in the code).

## Measurement model

The measured range to anchor $`i`$ at $`(a_{x,i}, a_{y,i})`$ is

```math
r_i = \sqrt{(p_x - a_{x,i})^2 + (p_y - a_{y,i})^2} + v_i
```

where $`v_i`$ is measurement noise with standard deviation `SIGMA_RANGE`. In the code the predicted ranges from the predicted position to all anchors are:

```python
diff = x[:2].T - anchors                                        # Nx2
predicted_ranges = np.linalg.norm(diff, axis=1).reshape(-1, 1)  # Nx1
```

The linearized measurement matrix $`\mathbf{H}`$ (Jacobian) contains the unit vectors from the anchors to the tag. These are the same direction cosines as in the least-squares solution. The range does not depend on the velocity, so the velocity columns are zeros:

```python
H = np.zeros((len(measured_ranges), 4))
H[:, :2] = diff / predicted_ranges
```

## The filter

Each epoch has two steps.

**1. Prediction.** The state is moved forward with the motion model and its uncertainty $`\mathbf{P}`$ grows:

```math
\mathbf{x} = \mathbf{F}\,\mathbf{x}, \qquad
\mathbf{P} = \mathbf{F}\,\mathbf{P}\,\mathbf{F}^T + \mathbf{Q}
```

```python
x = F @ x
P = F @ P @ F.T + Q
```

**2. Update.** The difference between the measured and predicted ranges corrects the prediction. The Kalman gain $`\mathbf{K}`$ decides how much the measurements are trusted compared to the prediction:

```math
\begin{aligned}
\mathbf{y} &= \mathbf{r} - h(\mathbf{x}) \\
\mathbf{S} &= \mathbf{H}\,\mathbf{P}\,\mathbf{H}^T + \mathbf{R} \\
\mathbf{K} &= \mathbf{P}\,\mathbf{H}^T\,\mathbf{S}^{-1} \\
\mathbf{x} &= \mathbf{x} + \mathbf{K}\,\mathbf{y} \\
\mathbf{P} &= (\mathbf{I} - \mathbf{K}\,\mathbf{H})\,\mathbf{P}
\end{aligned}
```

```python
R = np.eye(len(measured_ranges)) * SIGMA_RANGE**2
y = measured_ranges - predicted_ranges
S = H @ P @ H.T + R
K = P @ H.T @ np.linalg.inv(S)
x = x + K @ y
P = (np.eye(4) - K @ H) @ P
```

The least-squares solution iterates the position many times in each epoch. The EKF corrects the position only once per epoch and then moves on to the next epoch. One correction is enough, because the predicted position is already close to the true position.

## Tuning

The behaviour of the filter is set with two parameters at the beginning of `ekf_cv.py`:

| Parameter | Meaning | Effect |
|-----------|---------|--------|
| `SIGMA_RANGE` | Std of a range measurement [m] | Larger value: measurements are trusted less, smoother track |
| `SIGMA_ACCEL` | Std of random acceleration [m/s²] | Larger value: follows fast motion better, but the track is noisier |

The ratio of `SIGMA_ACCEL` and `SIGMA_RANGE` matters most. A slowly moving tag needs a small `SIGMA_ACCEL`.

## Results

The figure shows the EKF track (blue) and the position estimated by the Decawave tag (red). The EKF track is smoother than the Decawave estimate, but not necessarily more accurate.

![](images/ekf_moving.png)

## Further development

The position estimation can be improved by using an inertial measurement unit (IMU). The IMU gives the acceleration and the direction of motion (heading). The acceleration measurements of the IMU are used in the prediction step instead of the assumed constant velocity.

On a mobile robot, wheel encoders can be added as well. The heading of the robot is then added to the state, and the constant velocity model is replaced with a robot motion model. The encoders give the speed of the robot and the gyro of the IMU gives the turning rate. With the IMU and the encoders the prediction follows fast motion and turns well, but it drifts over time. The UWB ranges remove the drift, because they give an absolute position.

This module was developed as a part of project MUP - Mobiilirobottien uudet paikannusmenetelmät, which is funded by Töysän Säästöpankkisäätiö.

Claude (Anthropic) was used as an assistant in improving the EKF implementation, making the NumPy expressions clearer and formatting the equations in this document.
