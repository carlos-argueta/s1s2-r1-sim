import numpy as np

ORIGIN_LAT = 24.625832
ORIGIN_LON = 121.828963
ORIGIN_ALT = 0.0

NOISE_SIGMA_H = 0.5   # horizontal std-dev in metres 
NOISE_SIGMA_V = 1.5   # vertical is ~3x worse

def setup(db):
    db.per_instance_state.drift_x = 0.0
    db.per_instance_state.drift_y = 0.0

def compute(db):
    x = db.inputs.position[0]
    y = db.inputs.position[1]
    z = db.inputs.position[2]

    # print(f"Raw position: x={x:.2f} m, y={y:.2f} m, z={z:.2f} m")

    # Correlated (random walk) noise 
    db.per_instance_state.drift_x += np.random.normal(0, NOISE_SIGMA_H * 0.1)
    db.per_instance_state.drift_y += np.random.normal(0, NOISE_SIGMA_H * 0.1)
    
    # Clamp drift so it doesn't wander forever
    db.per_instance_state.drift_x = np.clip(db.per_instance_state.drift_x, -NOISE_SIGMA_H*3, NOISE_SIGMA_H*3)
    db.per_instance_state.drift_y = np.clip(db.per_instance_state.drift_y, -NOISE_SIGMA_H*3, NOISE_SIGMA_H*3)

    x += db.per_instance_state.drift_x + np.random.normal(0, NOISE_SIGMA_H * 0.3)
    y += db.per_instance_state.drift_y + np.random.normal(0, NOISE_SIGMA_H * 0.3)
    z += np.random.normal(0, NOISE_SIGMA_V)

    lat = ORIGIN_LAT + (y / 111111.0)
    lon = ORIGIN_LON + (x / (111111.0 * np.cos(np.radians(lat))))  
    alt = ORIGIN_ALT + z

    db.outputs.latitude  = lat
    db.outputs.longitude = lon
    db.outputs.altitude  = alt

    # Covariance diagonal [σ_lat², σ_lon², σ_alt²]
    s2h = NOISE_SIGMA_H ** 2
    s2v = NOISE_SIGMA_V ** 2
    db.outputs.position_covariance = [s2h, 0.0, 0.0,
                                       0.0, s2h, 0.0,
                                       0.0, 0.0, s2v]

    # IMPORTANT: pass execution token to downstream nodes
    db.outputs.execOut = db.inputs.execIn
    
    # Return True to indicate successful computation
    return True