import numpy as np
from filterpy.kalman import UnscentedKalmanFilter
from filterpy.kalman import MerweScaledSigmaPoints


# ── State & measurement dimensions ───────────────────────────────────────────
#
#  State vector  x = [X, Y, Z, Vx, Vy, Vz]  (km, km/s) ECI Cartesian coordinates
#  Measurement z = [RA, DEC] (radians) Line-of-Sight celestial angles
#
DIM_X = 6   # 6-DOF state space
DIM_Z = 2   # RA and DEC measurements

MU = 3.986004418e5  # Earth gravitational parameter (km^3/s^2)


# ── 6-DOF Keplerian Motion Model (RK4 Integration) ───────────────────────────

def gravity_acc(r):
    """Calculate the central body acceleration (km/s^2) for position r (km)."""
    r_mag = np.linalg.norm(r)
    if r_mag < 1e-6:
        return np.zeros(3)
    return - (MU / (r_mag**3)) * r


def state_derivative(x):
    """
    Derivative of 6-DOF state vector [X, Y, Z, Vx, Vy, Vz].
    dx/dt = [Vx, Vy, Vz, Ax, Ay, Az]
    """
    r = x[0:3]
    v = x[3:6]
    a = gravity_acc(r)
    return np.concatenate([v, a])


def fx(x, dt):
    """
    State transition model. Predicts 6-DOF orbit state dt seconds forward using
    4th-order Runge-Kutta integration under 2-body Keplerian gravity.
    """
    k1 = state_derivative(x)
    k2 = state_derivative(x + 0.5 * dt * k1)
    k3 = state_derivative(x + 0.5 * dt * k2)
    k4 = state_derivative(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ── Measurement Model: Orbit position to RA/DEC angles ───────────────────────

def hx(x, station_pos=None):
    """
    Maps 6-DOF orbit state (Cartesian ECI) to celestial angles (RA, DEC)
    as observed from a given ground station position.

    Args:
        x:           6-DOF state vector [X, Y, Z, Vx, Vy, Vz]
        station_pos: ECI position [Xs, Ys, Zs] of the ground tracking station (km).
                     If None, defaults to coordinate center.

    Returns:
        np.array of shape (2,) representing [RA, DEC] in radians.
    """
    r_target = x[0:3]
    
    if station_pos is None:
        station_pos = np.zeros(3)
        
    # Relative position vector in ECI
    rho = r_target - station_pos
    rho_xy_mag = np.sqrt(rho[0]**2 + rho[1]**2)
    
    # RA = arctan2(y, x) normalised to [0, 2pi)
    ra = np.arctan2(rho[1], rho[0]) % (2.0 * np.pi)
    
    # DEC = arctan2(z, sqrt(x^2 + y^2))
    dec = np.arctan2(rho[2], rho_xy_mag)
    
    return np.array([ra, dec])


# ── 6-DOF UKF Factory ────────────────────────────────────────────────────────

def build_ukf(initial_state, dt=1.0,
              process_noise_std=0.01,
              measurement_noise_std=0.001,
              station_pos=None):
    """
    Constructs and initialises a 6-DOF Unscented Kalman Filter.

    Args:
        initial_state:         np.array shape (6,) [X, Y, Z, Vx, Vy, Vz]
        dt:                    time-step between filter steps (s)
        process_noise_std:     model uncertainty standard deviation (acceleration noise km/s^2)
        measurement_noise_std: expected angular measurement noise (rad) e.g., telescope resolution
        station_pos:           ground station position ECI vector

    Returns:
        UnscentedKalmanFilter instance configured for orbital tracking.
    """
    points = MerweScaledSigmaPoints(
        n=DIM_X,
        alpha=1e-3,   # standard small value for highly non-linear dynamics
        beta=2.0,     # optimal for Gaussian distributions
        kappa=0.0
    )

    # We wrap the measurement function hx to include the station position
    def hx_wrapped(x):
        return hx(x, station_pos)

    # We wrap state transition fx to pass dt
    def fx_wrapped(x, dt):
        return fx(x, dt)

    ukf = UnscentedKalmanFilter(
        dim_x=DIM_X,
        dim_z=DIM_Z,
        dt=dt,
        fx=fx_wrapped,
        hx=hx_wrapped,
        points=points
    )

    ukf.x = initial_state.copy()

    # Initial state covariance: position error covariance ~100 km^2, velocity covariance ~1 km^2/s^2
    ukf.P = np.diag([100.0, 100.0, 100.0, 1.0, 1.0, 1.0])

    # Process noise covariance matrix
    # Relates to unmodelled dynamics (solar radiation pressure, J2 perturbation, atmospheric drag)
    q_pos = (0.5 * (dt**2) * process_noise_std)**2
    q_vel = (dt * process_noise_std)**2
    ukf.Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])

    # Measurement noise covariance matrix (isotropic RA/DEC noise)
    ukf.R = np.eye(DIM_Z) * (measurement_noise_std**2)

    return ukf


# ── Satellite Tracker Wrapper ────────────────────────────────────────────────

class SatelliteTracker:
    """
    Handles state updates and predictions for tracking satellites in 6-DOF ECI space.
    Integrates astrometric line-of-sight measurements.
    """

    def __init__(self, dt=1.0, process_noise_std=0.005, measurement_noise_std=0.0005, station_pos=None):
        self.dt = dt
        self.pns = process_noise_std
        self.mns = measurement_noise_std
        self.station_pos = station_pos if station_pos is not None else np.array([6378.137, 0.0, 0.0])
        self.ukf = None

    def update(self, radec_measurement):
        """
        Feeds one RA/DEC angular observation into the filter.

        Args:
            radec_measurement: np.array of shape (2,) [RA, DEC] in degrees,
                               or None if satellite is not detected.

        Returns:
            np.array shape (6,) [X, Y, Z, Vx, Vy, Vz] current ECI state estimate, or None.
        """
        if self.ukf is None:
            if radec_measurement is None:
                return None
            
            # Rough range estimation (e.g., LEO distance of ~800 km altitude + Earth radius)
            ra_rad = np.radians(radec_measurement[0])
            dec_rad = np.radians(radec_measurement[1])
            rho_guess = 800.0  # Assumed LEO range
            
            # Unit LOS vector
            los = np.array([
                np.cos(dec_rad) * np.cos(ra_rad),
                np.cos(dec_rad) * np.sin(ra_rad),
                np.sin(dec_rad)
            ])
            
            # Position estimate
            r_init = self.station_pos + rho_guess * los
            
            # Velocity estimate: circular orbit approximation in direction perpendicular to position
            v_mag = np.sqrt(MU / np.linalg.norm(r_init))
            r_unit = r_init / np.linalg.norm(r_init)
            
            # Derive a perpendicular velocity vector in the equatorial plane
            v_init = np.cross(r_unit, [0.0, 0.0, 1.0])
            v_init = (v_init / np.linalg.norm(v_init)) * v_mag
            
            initial_state = np.concatenate([r_init, v_init])
            
            self.ukf = build_ukf(
                initial_state=initial_state,
                dt=self.dt,
                process_noise_std=self.pns,
                measurement_noise_std=np.radians(self.mns),
                station_pos=self.station_pos
            )
            return self.ukf.x.copy()

        # Step 1: Predict forward
        self.ukf.predict()

        # Step 2: Measurement Update (if observation is available)
        if radec_measurement is not None:
            z = np.radians(radec_measurement)
            # Normalise measurements to correct for angle wrap-around
            # (simplification: clamp measurement to ra difference relative to prior prediction)
            z_pred = hx(self.ukf.x, self.station_pos)
            z[0] = z_pred[0] + np.arctan2(np.sin(z[0] - z_pred[0]), np.cos(z[0] - z_pred[0]))
            
            self.ukf.update(z)

        return self.ukf.x.copy()

    @property
    def state(self):
        """Current [X, Y, Z, Vx, Vy, Vz] estimate, or None before first detection."""
        return self.ukf.x.copy() if self.ukf is not None else None


if __name__ == "__main__":
    # Test UKF simulation
    tracker = SatelliteTracker(dt=1.0)
    # LEO orbit pass simulated at RA=45.0, DEC=30.0 degrees
    state = tracker.update(np.array([45.0, 30.0]))
    print("Initialised UKF 6-DOF state:")
    print(f"  Pos: {state[0:3]} km")
    print(f"  Vel: {state[3:6]} km/s")
    
    state_pred = tracker.update(np.array([45.1, 30.05]))
    print("Propagated and updated state:")
    print(f"  Pos: {state_pred[0:3]} km")
